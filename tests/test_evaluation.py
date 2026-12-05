from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import yaml

import evaluate as runner

ROOT = Path(__file__).resolve().parents[1]


def test_cli_defaults_algorithm_parsing_and_validation():
    assert runner.SUPPORTED_ALGORITHMS == ("AORePlan", "ARPE", "HSRR")
    with patch.object(sys, "argv", ["evaluate.py"]):
        args = runner.parse_args()
    assert args.algorithms == ["AORePlan"]
    assert runner.parse_agent_counts(args) == list(range(50, 501, 50))
    assert runner.parse_seeds(args) == [0]
    assert args.map_list == "maps/test.yaml" and args.map_file is None

    assert runner.parse_algorithms("all") == ["AORePlan", "ARPE", "HSRR"]
    assert runner.parse_algorithms("aoreplan, arpe, hsrr") == ["AORePlan", "ARPE", "HSRR"]
    with pytest.raises(Exception):
        runner.parse_algorithms("UnknownAlgo")

    assert runner.parse_agent_counts(SimpleNamespace(agents="100, 50, 100")) == [50, 100]
    assert runner.parse_seeds(SimpleNamespace(seeds="42, 0, 42")) == [0, 42]
    for bad in ("", ",,", "0", "-1", "50,abc"):
        with pytest.raises(ValueError):
            runner.parse_agent_counts(SimpleNamespace(agents=bad))
    for bad in ("", ",,", "0,abc"):
        with pytest.raises(ValueError):
            runner.parse_seeds(SimpleNamespace(seeds=bad))


@pytest.mark.parametrize(
    "options",
    [["--workers", "0"], ["--max-steps", "0"], ["--obs-radius", "0"], ["--map-file", "a.map", "--map-list", "b.yaml"], ["--unknown-flag"]],
)
def test_invalid_cli_options_rejected_before_running(monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["evaluate.py", *options])
    with patch.object(runner, "run_experiments") as run:
        with pytest.raises((ValueError, SystemExit)):
            runner.main()
    run.assert_not_called()


def test_map_loaders_and_task_building(tmp_path, monkeypatch):
    # Plain grid keeps border; MovingAI format translates terrain characters.
    plain = tmp_path / "tiny.map"
    plain.write_text("#####\n#...#\n#####\n", encoding="utf-8")
    assert runner.load_map_text(plain) == {"map_name": "tiny.map", "map_text": "#####\n#...#\n#####"}

    movingai = tmp_path / "mai.map"
    movingai.write_text("type octile\nheight 2\nwidth 3\nmap\n.G@\nTWS\n", encoding="utf-8")
    assert runner.load_map_text(movingai) == {"map_name": "mai.map", "map_text": "..#\n##."}

    # YAML map list validation.
    for payload in ({}, [], {"tiny": None}, {"tiny": ""}, {"": "..."}, {"tiny": "...\n.."}):
        bad = tmp_path / "bad.yaml"
        bad.write_text(yaml.safe_dump(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            runner.load_map_list_snapshot(bad)

    # Default run expands all 36 test maps x 10 agent counts = 360 tasks.
    tasks = []
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--main-dir", str(ROOT)])
    monkeypatch.setattr(runner, "run_experiments", lambda rows, _w: (tasks.extend(rows) or [], 0.0))
    monkeypatch.setattr(runner, "save_results", lambda *_a: None)
    runner.main()
    assert len(tasks) == 360 and all(t["algorithm"] == "AORePlan" for t in tasks)

    # Explicit --map-file overrides default map list.
    custom_tasks = []
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--main-dir", str(tmp_path), "--map-file", "tiny.map", "--agents", "2"])
    monkeypatch.setattr(runner, "run_experiments", lambda rows, _w: (custom_tasks.extend(rows) or [], 0.0))
    runner.main()
    assert len(custom_tasks) == 1 and custom_tasks[0]["map_name"] == "tiny.map"


def test_episode_fresh_builds_error_capture_and_arpe_wiring():
    artifact = SimpleNamespace(weights_path=Path("w"), checkpoint_path=Path("c"))
    with patch.object(runner, "_load_arpe_candidate_artifact", return_value=artifact), patch("agents.arpe.ARPE") as arpe_cls:
        runner.build_algorithm("ARPE", ".", 42, arpe_candidate_manifest="manifest.json")
    assert arpe_cls.call_args.args[0] is artifact and arpe_cls.call_args.kwargs == {"seed": 42, "device": "auto"}

    task = {"algorithm": "AORePlan", "main_dir": ".", "seed": 42, "map_name": "m", "max_steps": 16, "num_agents": 4, "animate": False}
    first, second = object(), object()
    with patch.object(runner, "build_algorithm", side_effect=[first, second]) as build, patch.object(runner, "run_algorithm", return_value={}) as run:
        assert "error" not in runner.run_single_experiment(task)
        assert "error" not in runner.run_single_experiment(task)
    assert build.call_count == 2 and [c.args[0] for c in run.call_args_list] == [first, second]

    with patch.object(runner, "build_algorithm", side_effect=RuntimeError("boom")):
        failed = runner.run_single_experiment(task)
    assert failed["error"] == "boom" and "RuntimeError: boom" in failed["traceback"]
    assert "avg_throughput" not in failed


@pytest.mark.parametrize("on_target", ["restart", "finish"])
def test_single_episode_execution_and_save_results(tmp_path, monkeypatch, capsys, on_target):
    class MoveRight:
        def after_reset(self):
            self.actions, self.dones = [], []

        def set_grid_config(self, cfg):
            self.grid_config = cfg

        def set_env(self, env):
            self.env = env

        def act(self, obs, *_a):
            self.actions.append([4] * len(obs))
            return self.actions[-1]

        def after_step(self, dones):
            self.dones.append(list(dones))

    policy = MoveRight()
    result = runner.run_algorithm(
        policy,
        map_name="step",
        max_episode_steps=1,
        seed=42,
        num_agents=1,
        obs_radius=1,
        animate=False,
        on_target=on_target,
        collision_system="block_both",
        map_text="\n".join(["......."] * 5),
        agents_xy=[[2, 1]],
        targets_xy=[[[2, 2], [2, 3]]] if on_target == "restart" else [[2, 2]],
    )
    assert policy.grid_config.seed == 42 and policy.actions == [[4]] and policy.dones == [[True]]
    assert np.asarray(policy.env.grid.get_agents_xy(ignore_borders=True)).tolist() == [[2, 2]]
    if on_target == "restart":
        assert result["avg_throughput"] == 1.0
    else:
        assert result["ISR"] == 1.0 and result["CSR"] == 1.0 and result["ep_length"] == 1

    # Progress output and atomic save.
    row = {"algorithm": "ARPE", "map_name": "m", "num_agents": 10, "seed": 0, "error": None, "on_target": on_target, "avg_throughput": 1.2, "ISR": 1.0, "CSR": 0.5}
    monkeypatch.setattr(runner, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(runner, "run_single_experiment", lambda _t: dict(row))
    rows, _ = runner.run_experiments([{}], workers=1)
    out = capsys.readouterr().out
    assert ("throughput=1.2000" if on_target == "restart" else "isr=100.0% csr=50.0%") in out
    saved = runner.save_results(rows, {"algorithms": ["ARPE"]}, tmp_path, "out.json")
    assert json.loads(saved.read_text(encoding="utf-8")) == {"metadata": {"algorithms": ["ARPE"]}, "results": rows}
