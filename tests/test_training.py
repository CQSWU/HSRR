from __future__ import annotations

from copy import deepcopy
from functools import partial
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import yaml
from pydantic import ValidationError
from sample_factory.algo.learning.learner import Learner
from sample_factory.algo.utils.context import global_env_registry

import train_arpe
import train_switcher
from agents.arpe import ARPEWeights
from agents.controller import switcher_observation_space
from learning.config import Environment, Experiment
from learning.encoder import make_actor_critic, make_encoder
from learning.grid_memory import GridMemory
from pomapf_env.switcher import SwitcherEnv

ROOT = Path(__file__).resolve().parents[1]


def _arpe_yaml():
    return yaml.safe_load((ROOT / "configs/train_arpe.yaml").read_text(encoding="utf-8"))


def _switcher_yaml():
    return yaml.safe_load((ROOT / "configs/train_switcher.yaml").read_text(encoding="utf-8"))


# --- Schema, encoder factories, GridMemory, checkpoint patch ---


def test_config_schema_factories_and_grid_memory_validation():
    cfg = _arpe_yaml()
    cfg["environment"]["grid_config"].update(
        num_agents=16, max_episode_steps=128, on_target="finish", collision_system="priority", map_name="maps/custom.yaml"
    )
    cfg["async_ppo"].update(num_workers=32, batch_size=8192, num_epochs=2)
    saved = deepcopy(cfg)
    exp = Experiment(**cfg)
    assert exp.async_ppo.num_workers == 32 and exp.environment.grid_config.num_agents == 16 and cfg == saved

    # Unknown schema keys and unsupported encoders fail explicitly.
    bad = deepcopy(cfg)
    bad["async_ppo"]["ppo_epochs"] = bad["async_ppo"].pop("num_epochs")
    with pytest.raises(ValidationError):
        train_arpe.validate_config(bad)

    for bad_enc in ("epom_trace", "unknown_encoder"):
        bad_cfg = deepcopy(cfg)
        bad_cfg["experiment_settings"]["encoder_custom"] = bad_enc
        with pytest.raises(ValidationError):
            Experiment(**bad_cfg)
        with pytest.raises(ValueError, match="Unsupported or retired"):
            make_encoder(SimpleNamespace(encoder_custom=bad_enc), None)
        with pytest.raises(ValueError, match="Unsupported or retired"):
            make_actor_critic(SimpleNamespace(encoder_custom=bad_enc), None, None)

    # GridMemory rejects even or non-square arrays.
    mem = GridMemory()
    for shape in ((4, 4), (3, 5), (3,)):
        with pytest.raises(ValueError):
            mem.update(0, 0, np.zeros(shape, dtype=np.float32))

    # Switcher observation spaces are independent copies with expected bounds.
    s1, s2 = switcher_observation_space(), switcher_observation_space()
    assert s1["obs"].shape == (3, 11, 11) and s1["caar_action"].shape == (5,)
    s2["extra"] = s2["xy"]
    assert "extra" not in s1.spaces


def test_checkpoint_loading_patch_is_idempotent_and_retries_three_times():
    train_arpe._patch_checkpoint_loading()
    first = Learner.load_checkpoint
    train_arpe._patch_checkpoint_loading()
    assert Learner.load_checkpoint is first

    root_cause = OSError("corrupt checkpoint")
    with patch("train_arpe.torch.load", side_effect=root_cause) as mocked:
        with pytest.raises(RuntimeError) as raised:
            Learner.load_checkpoint([Path("broken.pth")], torch.device("cpu"))
    assert mocked.call_count == 3 and raised.value.__cause__ is root_cause


# --- train_arpe env factory & resume overrides ---


def test_create_pogema_env_and_resume_override_sync(tmp_path, monkeypatch):
    env_cfg = Environment()
    cfg = SimpleNamespace(full_config={"environment": env_cfg.dict()})
    base, wrapped = object(), object()
    factory, matrix = Mock(return_value=base), Mock(return_value=wrapped)
    monkeypatch.setattr(train_arpe, "_ensure_patched", lambda: None)
    monkeypatch.setattr(train_arpe, "make_pomapf", factory)
    monkeypatch.setattr(train_arpe, "MatrixObservationWrapper", matrix)
    assert train_arpe.create_pogema_env("POMAPF-v0", cfg=cfg) is wrapped
    factory.assert_called_once_with(grid_config=env_cfg.grid_config)

    with pytest.raises(RuntimeError, match="train_switcher.py"):
        train_arpe.create_pogema_env("POMAPF-HSRR-v0", cfg=None)

    # Resume sync updates only the named run when explicit overrides exist.
    selected = tmp_path / "selected-run" / "config.json"
    other = tmp_path / "newer-run" / "config.json"
    for path, frames in ((selected, 50_000_000), (other, 7)):
        path.parent.mkdir()
        path.write_text(json.dumps({"train_for_env_steps": frames, "full_config": {"experiment_settings": {"train_for_env_steps": frames}}}), encoding="utf-8")
    os.utime(selected, ns=(1_000_000_000, 1_000_000_000))
    os.utime(other, ns=(2_000_000_000, 2_000_000_000))
    other_bytes = other.read_bytes()

    flat = SimpleNamespace(train_dir=str(tmp_path), experiment="selected-run", train_for_env_steps=100_000_000, cli_args={"seed": 42})
    orig_bytes = selected.read_bytes()
    train_arpe._sync_resume_cli_overrides(flat, set())
    assert selected.read_bytes() == orig_bytes and flat.cli_args == {"seed": 42}

    train_arpe._sync_resume_cli_overrides(flat, {"train_for_env_steps"})
    saved = json.loads(selected.read_text(encoding="utf-8"))
    assert saved["train_for_env_steps"] == 100_000_000
    assert saved["full_config"]["experiment_settings"]["train_for_env_steps"] == 100_000_000
    assert flat.cli_args["train_for_env_steps"] == 100_000_000
    assert other.read_bytes() == other_bytes


# --- train_switcher config, CLI, and SwitcherEnv ---


def test_train_switcher_config_cli_resume_and_validate_only(tmp_path, monkeypatch, capsys):
    cfg = _switcher_yaml()
    manifest = json.loads((ROOT / "configs/arpe.json").read_text(encoding="utf-8"))
    assert cfg["candidate_policy"] == manifest
    flat = train_switcher.prepare_switcher_config(cfg)
    assert flat.env == train_switcher.ENV_NAME and flat.encoder_custom == "switcher"
    assert flat.candidate_policy == ARPEWeights.from_mapping(manifest, ROOT).as_dict()
    assert flat.full_config["environment"]["grid_config"]["num_agents"] == 200

    # --validate-only prints summary without starting training or writing files.
    monkeypatch.setattr(train_switcher, "register_switcher_components", lambda: None)
    monkeypatch.setattr(train_switcher, "run_rl", lambda *_a: pytest.fail("started training"))
    assert train_switcher.main(["--config_path", str(ROOT / "configs/train_switcher.yaml"), "--train_dir", str(tmp_path), "--validate-only"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["validated"] is True and report["num_agents"] == 200 and not list(tmp_path.iterdir())

    # Resume run updates config.json without touching checkpoint file.
    saved_path = tmp_path / "run1" / "config.json"
    saved_path.parent.mkdir()
    saved_path.write_text(json.dumps({"train_for_env_steps": 100, "full_config": {"environment": {"grid_config": {"num_agents": 50}}}}))
    ckpt = saved_path.parent / "checkpoint_p0" / "checkpoint_000001_000000100.pth"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"weights")
    seen = []
    monkeypatch.setattr(train_switcher, "run_rl", lambda c: seen.append(c) or 0)
    assert train_switcher.main(["--config_path", str(ROOT / "configs/train_switcher.yaml"), "--run_name", "run1", "--train_dir", str(tmp_path), "--train_for_env_steps", "200"]) == 0
    saved = json.loads(saved_path.read_text())
    assert saved["train_for_env_steps"] == 200 and saved["full_config"]["environment"]["grid_config"]["num_agents"] == 200
    assert saved["restart_behavior"] == "resume" and saved["use_env_info_cache"] is False
    assert ckpt.read_bytes() == b"weights"


class _FrozenCandidate:
    def __init__(self, artifact, *, seed, device):
        self.artifact = artifact
        self.reset_count = 0
        self.steps = 0

    def after_reset(self):
        self.reset_count += 1

    def set_grid_config(self, cfg):
        self.grid_config = cfg

    def set_env(self, env):
        self.env = env

    def after_step(self, _dones):
        self.steps += 1

    def act(self, observations, *_args):
        return [4] * len(observations)


@pytest.mark.parametrize("collision", ["block_both", "soft"])
def test_switcher_env_rollout_and_reward_independence(collision, monkeypatch):
    registry = global_env_registry()
    original_registry = registry.copy()
    monkeypatch.setattr(train_arpe, "_CUSTOM_COMPONENTS_REGISTERED", False)
    monkeypatch.setattr(train_switcher, "SwitcherEnv", partial(SwitcherEnv, candidate_factory=_FrozenCandidate))
    try:
        train_switcher.register_switcher_components()
        factory = registry[train_switcher.ENV_NAME]
        cfg = SimpleNamespace(
            full_config={
                "candidate_policy": json.loads((ROOT / "configs/arpe.json").read_text(encoding="utf-8")),
                "environment": {
                    "name": train_switcher.ENV_NAME,
                    "switcher_caar_device": "cpu",
                    "grid_config": {
                        "map": "\n".join(["......."] * 7),
                        "num_agents": 2,
                        "seed": 0,
                        "obs_radius": 5,
                        "on_target": "restart",
                        "collision_system": collision,
                        "max_episode_steps": 3,
                    },
                },
            }
        )
        with pytest.raises(ValueError, match="cannot construct"):
            factory("POMAPF-v0", cfg=cfg)
        env = factory(train_switcher.ENV_NAME, cfg=cfg)
        rewards_seen = []
        base_step = env.base_env.step
        monkeypatch.setattr(env.base_env, "step", lambda a: (res := base_step(a), rewards_seen.append(np.asarray(res[1], np.float32)))[0])
        try:
            with pytest.raises(RuntimeError, match="reset"):
                env.step([0, 1])
            obs, infos = env.reset(seed=0)
            assert len(obs) == len(infos) == 2
            for idx in range(6):
                assert all(env.observation_space.contains(o) for o in obs)
                assert tuple(env._prepared.switch_allowed_mask) == tuple(a != 0 for a in env._prepared.aoreplan_actions)
                obs, rewards, term, trunc, infos = env.step([idx % 2, (idx + 1) % 2])
                np.testing.assert_allclose(rewards, rewards_seen[-1], rtol=0, atol=0)
                assert len(obs) == len(rewards) == len(term) == len(trunc) == 2
            assert env.candidate.steps == 6 and env.candidate.reset_count >= 3
        finally:
            env.close()
    finally:
        registry.clear()
        registry.update(original_registry)
