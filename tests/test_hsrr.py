from __future__ import annotations

from copy import deepcopy
import inspect
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from agents import switcher as switcher_module
from agents.arpe import ARPEWeights
from agents.common import resolve_device
from agents.controller import (
    AO_BRANCH,
    SWITCHER_FIELD_SHAPES,
    SwitcherController,
    build_switcher_state,
    switcher_observation_space,
)
from agents.hsrr import HSRR, HSRRConfig
from agents.switcher import Switcher, SwitcherConfig
from learning.arpe_actor_critic import InferenceCorrection
from planning.aoreplan import AORePlanStep
from pomapf_env.switcher import SwitcherEnv

ROOT = Path(__file__).resolve().parents[1]


def _obs(count=1, position=(0, 0), target=(0, 5)):
    return [
        {
            "obstacles": np.zeros((11, 11), dtype=np.float32),
            "agents": np.zeros((11, 11), dtype=np.float32),
            "xy": (position[0] + i, position[1]),
            "target_xy": (target[0] + i, target[1]),
        }
        for i in range(count)
    ]


class _FakeARPE:
    def __init__(self, actions):
        self.actions = actions

    def act(self, *_args):
        return list(self.actions)

    def after_reset(self):
        pass

    def after_step(self, _dones):
        pass

    def set_grid_config(self, _cfg):
        pass

    def set_env(self, _env):
        pass


class _FakePlanner:
    def __init__(self, actions):
        self.actions = tuple(actions)
        self.commits = []

    def reset(self):
        pass

    def propose(self, observations):
        return AORePlanStep(actions=self.actions, planned_mask=(True,) * len(observations))

    def commit(self, mask):
        self.commits.append(tuple(mask))


# --- Device resolution ---


@pytest.mark.parametrize(
    "requested,cuda_ok,mps_ok,expected",
    [
        ("cpu", True, True, "cpu"),
        ("cuda", True, False, "cuda"),
        ("cuda:2", True, True, "cuda:2"),
        ("cuda:2", False, True, "mps"),
        ("cuda:2", False, False, "cpu"),
        ("auto", True, True, "cuda"),
        ("auto", False, True, "mps"),
        ("auto", False, False, "cpu"),
        ("mps", True, True, "cuda"),
        ("mps", False, True, "mps"),
    ],
)
def test_resolve_device_rules(monkeypatch, requested, cuda_ok, mps_ok, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_ok)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps_ok)
    assert resolve_device(requested) == torch.device(expected)


# --- SwitcherController protocol ---


def test_controller_wait_bypass_same_action_and_reverse_delegation():
    # Planner wait bypasses Switcher -> uses ARPE and never commits AORePlan wait.
    planner = _FakePlanner([0, 4, 0])
    ctrl = SwitcherController(_FakeARPE([1, 2, 3]), planner)
    prep = ctrl.prepare_actions(_obs(3))
    assert prep.switch_allowed_mask == (False, True, False)
    assert ctrl.resolve_actions([AO_BRANCH]) == (1, 4, 3)
    assert planner.commits == [(False, True, False)]

    # Same actions still enter Switcher and commit when actual == AORePlan.
    same_planner = _FakePlanner([4, 0])
    ctrl_same = SwitcherController(_FakeARPE([4, 0]), same_planner)
    assert ctrl_same.prepare_actions(_obs(2)).switch_allowed_mask == (True, False)
    assert ctrl_same.resolve_actions([0]) == (4, 0)
    assert same_planner.commits == [(True, True)]

    # Reverse non-wait moves stay eligible for Switcher.
    rev_planner = _FakePlanner([4])
    ctrl_rev = SwitcherController(_FakeARPE([1]), rev_planner)
    ctrl_rev.prepare_actions(_obs(1, (0, 0)))
    ctrl_rev.resolve_actions([1])
    rev_planner.actions = (3,)
    step2 = ctrl_rev.prepare_actions(_obs(1, (0, 1)))
    assert step2.switch_allowed_mask == (True,)
    assert ctrl_rev.resolve_actions([1]) == (3,)
    assert rev_planner.commits[-1] == (True,)


def test_controller_validation_and_error_recovery():
    arpe, planner = _FakeARPE([1]), _FakePlanner([4])
    ctrl = SwitcherController(arpe, planner)
    with pytest.raises(RuntimeError, match="prepare_actions"):
        ctrl.resolve_actions([AO_BRANCH])
    ctrl.prepare_actions(_obs(1))
    with pytest.raises(RuntimeError, match="previous switch decision"):
        ctrl.prepare_actions(_obs(1))
    with pytest.raises(ValueError, match="non-wait"):
        ctrl.resolve_actions([])
    assert ctrl.resolve_actions([AO_BRANCH]) == (4,)

    with pytest.raises(RuntimeError, match="Done mask"):
        ctrl.after_step([False, False])
    ctrl.after_step([True])

    # Agent count change requires reset.
    arpe.actions, planner.actions = [1, 1], (4, 4)
    ctrl.prepare_actions(_obs(2))
    with pytest.raises(RuntimeError, match="Agent count changed"):
        ctrl.resolve_actions([AO_BRANCH, AO_BRANCH])
    ctrl.after_reset()
    ctrl.prepare_actions(_obs(2))
    assert ctrl.resolve_actions([AO_BRANCH, AO_BRANCH]) == (4, 4)


@pytest.mark.parametrize("source", ["ARPE", "AORePlan"])
@pytest.mark.parametrize("action", [None, -1, 5, 1.5, float("nan")])
def test_controller_rejects_invalid_primitive_actions_and_incomplete_batches(source, action):
    planner = _FakePlanner([action if source == "AORePlan" else 4])
    ctrl = SwitcherController(_FakeARPE([action if source == "ARPE" else 1]), planner)
    with pytest.raises(RuntimeError, match=source):
        ctrl.prepare_actions(_obs(1))
    assert ctrl._pending is None
    assert planner.commits == ([(False,)] if source == "AORePlan" else [])

    bad_planner = _FakePlanner([4])
    bad_planner.propose = lambda _obs: AORePlanStep(actions=(4,), planned_mask=(False,))
    ctrl_bad = SwitcherController(_FakeARPE([1]), bad_planner)
    with pytest.raises(RuntimeError, match="AORePlan"):
        ctrl_bad.prepare_actions(_obs(1))
    assert bad_planner.commits == [(False,)]


# --- Switcher & HSRR assembly ---


def _assert_config_free_switcher(weights_dir, monkeypatch):
    assert not (weights_dir / "config.json").exists()
    monkeypatch.setattr(Path, "read_text", lambda *_a, **_k: pytest.fail("Switcher read a config"))
    policy = Switcher(SwitcherConfig(path_to_weights=str(weights_dir), device="cpu", seed=42))
    ckpt = torch.load(policy.checkpoint_path, map_location="cpu", weights_only=False)
    assert policy.ppo.state_dict().keys() == ckpt["model"].keys()
    assert policy.ppo.encoder.get_out_size() == 128 and not policy.ppo.cfg.use_rnn
    assert not policy.ppo.training and all(not p.requires_grad for p in policy.ppo.parameters())

    state = {k: np.zeros((16, *s), dtype=np.float32) for k, s in SWITCHER_FIELD_SHAPES.items()}
    state["caar_action"][:, 1] = 1.0
    state["aoreplan_action"][:, 4] = 1.0
    actions = policy.choose(state)
    assert actions.shape == (16,) and np.all(np.isin(actions, (0, 1)))
    policy.after_reset()
    np.testing.assert_array_equal(policy.choose(state), actions)


def test_switcher_checkpoint_selection_and_config_free_loading(tmp_path, monkeypatch):
    best = tmp_path / "best_000001.pth"
    best.touch()
    assert Switcher._resolve_checkpoint(tmp_path) == best.resolve()
    latest = tmp_path / "checkpoint_000002_000000200.pth"
    latest.touch()
    assert Switcher._resolve_checkpoint(tmp_path) == latest.resolve()

    switcher_module.register_custom_components()
    _, cfg = switcher_module.validate_config(
        {
            "name": "test-switcher",
            "experiment_settings": {"encoder_custom": "switcher", "hidden_size": 128, "normalize_input": False},
            "async_ppo": {"use_rnn": False},
        }
    )
    model = switcher_module.create_actor_critic(cfg, switcher_observation_space(), gym.spaces.Discrete(2))
    weights_dir = tmp_path / "synthetic"
    (weights_dir / "checkpoint_p0").mkdir(parents=True)
    torch.save({"model": model.state_dict()}, weights_dir / "checkpoint_p0" / "checkpoint_000001_000000100.pth")
    _assert_config_free_switcher(weights_dir, monkeypatch)


def test_hsrr_wiring_and_nonwait_filtering(monkeypatch):
    assert SwitcherEnv.controller_class is SwitcherController
    assert inspect.signature(HSRR).parameters["controller_factory"].default is SwitcherController

    class _FakeCandidate:
        def __init__(self, artifact, *, seed, device):
            self.artifact, self.seed, self.device = artifact, seed, torch.device("cpu")

        def after_reset(self):
            pass

    cfg = HSRRConfig(switcher=SwitcherConfig(path_to_weights="unused"))
    algo = HSRR(
        cfg,
        candidate_factory=_FakeCandidate,
        switcher_factory=lambda _c: SimpleNamespace(),
        planner_factory=lambda **_k: SimpleNamespace(reset=lambda: None),
    )
    mapping = json.loads((ROOT / "configs/arpe.json").read_text(encoding="utf-8"))
    assert algo.candidate.artifact == ARPEWeights.from_mapping(mapping, ROOT)

    # Explicit artifact skips manifest read.
    monkeypatch.setattr(Path, "read_text", lambda *_a, **_k: pytest.fail("read manifest"))
    explicit = object()
    algo2 = HSRR(
        cfg,
        candidate=explicit,
        candidate_factory=_FakeCandidate,
        switcher_factory=lambda _c: SimpleNamespace(),
        planner_factory=lambda **_k: SimpleNamespace(reset=lambda: None),
    )
    assert algo2.candidate.artifact is explicit

    # Only non-wait rows reach Switcher.choose().
    for allowed in ((False, True, False), (False, False, False)):
        features = {"obs": np.arange(3, dtype=np.float32)[:, None]}
        seen_batches, resolved = [], []
        hsrr = HSRR.__new__(HSRR)
        hsrr.switcher = SimpleNamespace(
            choose=lambda st: seen_batches.append(st["obs"]) or np.ones(len(st["obs"]), dtype=np.int64)
        )
        hsrr.controller = SimpleNamespace(
            prepare_actions=lambda *_a: SimpleNamespace(switch_allowed_mask=allowed, switcher_state=features),
            resolve_actions=lambda b: resolved.append(tuple(b)) or (1, 4, 3),
        )
        assert hsrr.act([{}, {}, {}]) == [1, 4, 3]
        assert resolved == [(1,) if any(allowed) else ()]
        if any(allowed):
            np.testing.assert_array_equal(seen_batches[0], features["obs"][[1]])
        else:
            assert seen_batches == []


def test_published_hsrr_and_switcher_checkpoints_when_available(tmp_path, monkeypatch):
    artifact = ARPEWeights.from_json(ROOT / "configs/arpe.json", ROOT)
    switcher_dir = ROOT / SwitcherConfig().path_to_weights
    if not artifact.checkpoint_path.is_file() or not any((switcher_dir / "checkpoint_p0").glob("*.pth")):
        pytest.skip("Published model weights are distributed separately")

    # Config-free Switcher checkpoint test.
    src_ckpt = Switcher._resolve_checkpoint(switcher_dir / "checkpoint_p0")
    copy_dir = tmp_path / "sw" / "checkpoint_p0"
    copy_dir.mkdir(parents=True)
    shutil.copyfile(src_ckpt, copy_dir / src_ckpt.name)
    _assert_config_free_switcher(tmp_path / "sw", monkeypatch)

    # Full HSRR CPU load and exact entropy-gated ARPE inference check.
    monkeypatch.undo()
    from sample_factory.algo.utils.tensor_dict import TensorDict
    from sample_factory.model.model_utils import get_rnn_size

    policy = HSRR(
        HSRRConfig(device="cpu", switcher=SwitcherConfig(path_to_weights=str(switcher_dir), device="cpu")),
        candidate=artifact,
    )
    model = policy.candidate.ppo
    assert isinstance(model.inference_correction, InferenceCorrection)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    batch = TensorDict(
        obs=torch.zeros(2, 3, 15, 15),
        xy=torch.zeros(2, 2),
        target_xy=torch.ones(2, 2),
        tau=torch.zeros(2, 1, 11, 11),
    )
    captured = {}
    hooks = [
        model.action_parameterization.register_forward_hook(lambda _m, _i, out: captured.update(base=out[0].detach())),
        model.trace_multiplier_head.register_forward_hook(lambda _m, _i, out: captured.update(raw=out.detach())),
    ]
    try:
        with torch.no_grad():
            out = model(batch, torch.zeros(2, get_rnn_size(policy.candidate.cfg)))
    finally:
        for hook in hooks:
            hook.remove()
    gate = (model._base_entropy(captured["base"]) > 0.01).unsqueeze(-1)
    torch.testing.assert_close(out["action_logits"], captured["base"] + gate * captured["raw"], rtol=0, atol=0)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())

    state = build_switcher_state(_obs(2), [1, 2], [4, 3])
    state["switch_allowed"] = np.ones((2, 1), dtype=np.float32)
    assert policy.switcher.choose(state).shape == (2,)
