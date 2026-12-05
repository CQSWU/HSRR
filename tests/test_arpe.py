from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from pydantic import ValidationError
from sample_factory.algo.utils.rl_utils import prepare_and_normalize_obs
from sample_factory.algo.utils.tensor_dict import TensorDict
from sample_factory.envs.create_env import create_env
from sample_factory.model.actor_critic import create_actor_critic
from sample_factory.model.model_utils import get_rnn_size
from torch import nn
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence

import agents.arpe as arpe_module
from agents.arpe import ARPE, ARPEWeights
from learning.arpe_actor_critic import (
    ARPEActorCritic,
    DIRECT_BONUS_SCALE,
    InferenceCorrection,
    RESIDUAL_SCALE,
    bounded_centered_residual,
    select_top2_low_pressure,
)
from learning.config import Experiment, checkpoint_experiment_config
from train_arpe import register_custom_components, validate_config

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "configs" / "train_arpe.yaml"


def _recipe():
    return yaml.safe_load(FORMAL.read_text(encoding="utf-8"))


def _routing_inputs(batch_size: int):
    return (
        torch.zeros(batch_size, 5),
        torch.ones(batch_size, 5),
        torch.arange(5, dtype=torch.float32).repeat(batch_size, 2, 1),
    )


@pytest.fixture
def correction_model():
    model = object.__new__(ARPEActorCritic)
    nn.Module.__init__(model)
    return model


@pytest.fixture(scope="module")
def full_model():
    register_custom_components()
    raw = _recipe()
    base = ROOT / raw["experiment_settings"]["epom_base_weights_path"]
    if not ((base / "config.json").is_file() or (base / "cfg.json").is_file()):
        pytest.skip("EPOM-L weights are distributed separately from Git")
    raw["global_settings"]["device"] = "cpu"
    _, cfg = validate_config(raw)
    env = create_env(cfg.env, cfg=cfg, env_config={})
    try:
        model = create_actor_critic(cfg, env.observation_space, env.action_space)
        observations, _ = env.reset()
        batch = TensorDict(
            {k: torch.from_numpy(np.stack([o[k] for o in observations])).float() for k in observations[0]}
        )
        batch = prepare_and_normalize_obs(model, batch)
    finally:
        env.close()
    return model, batch, cfg


# --- Config & ARPEWeights contracts ---


def test_arpe_config_manifest_and_checkpoint_filter(tmp_path):
    raw = _recipe()
    exp = Experiment(**raw)
    assert exp.experiment_settings.encoder_custom == "epom_trace_context"
    assert exp.experiment_settings.hidden_size == 512
    assert exp.experiment_settings.learning_rate == 0.0001
    assert exp.experiment_settings.train_for_env_steps == 1_000_000_000
    assert exp.experiment_settings.epom_base_weights_path == "weights/EPOM-L"
    assert exp.async_ppo.exploration_loss_coeff == 0.0
    assert exp.environment.tau_radius == 5
    assert exp.environment.grid_memory_obs_radius == 7
    assert exp.environment.grid_config.map_name == "maps/train.yaml"

    # Unknown keys fail strict Experiment validation, while checkpoint_experiment_config strips them.
    augmented = deepcopy(raw)
    augmented["experiment_settings"]["legacy_unused_key"] = "old"
    augmented["environment"]["legacy_env_flag"] = True
    with pytest.raises(ValidationError):
        Experiment(**augmented)
    snapshot = deepcopy(augmented)
    cleaned = checkpoint_experiment_config(augmented)
    assert augmented == snapshot
    assert Experiment(**cleaned).dict() == exp.dict()

    # ARPEWeights relative/absolute roundtrip and required keys.
    manifest = json.loads((ROOT / "configs/arpe.json").read_text(encoding="utf-8"))
    assert set(manifest) == {"weights_path", "checkpoint_path", "base_weights_path", "base_checkpoint_path"}
    artifact = ARPEWeights.from_mapping(manifest, ROOT)
    assert ARPEWeights.from_mapping(artifact.as_dict(), ROOT) == artifact

    abs_manifest = dict(manifest, checkpoint_path=str((tmp_path / "ckpt.pth").resolve()))
    abs_artifact = ARPEWeights.from_mapping(abs_manifest, tmp_path)
    assert abs_artifact.checkpoint_path.is_absolute()
    with pytest.raises(KeyError, match="checkpoint_path"):
        ARPEWeights.from_mapping({"weights_path": "a", "base_weights_path": "b", "base_checkpoint_path": "c"}, tmp_path)


# --- ARPEActorCritic math & training/inference rules ---


def test_fusion_bounded_residual_and_top2_routing():
    trace = torch.randn(3, 32, requires_grad=True)
    hidden = torch.randn(3, 512, requires_grad=True)
    logits = torch.randn(3, 5, requires_grad=True)
    fused = ARPEActorCritic.compose_paper_entropy_fusion_input(trace, hidden, logits)
    assert fused.shape == (3, 549)
    fused.sum().backward()
    assert trace.grad is not None and hidden.grad is None and logits.grad is None

    raw = torch.tensor([[20.62, -30.0, 0.0, 2.0, -1.0], [4.0] * 5], requires_grad=True)
    res = bounded_centered_residual(raw)
    expected = RESIDUAL_SCALE * torch.tanh(raw)
    expected = expected - expected.mean(dim=-1, keepdim=True)
    torch.testing.assert_close(res, expected, rtol=0, atol=0)
    torch.testing.assert_close(res.mean(dim=-1), torch.zeros(2), rtol=0, atol=1e-6)
    torch.testing.assert_close(res[1], torch.zeros(5), rtol=0, atol=1e-6)

    route = select_top2_low_pressure(
        torch.tensor([[99.0, 2.0, 1.5, 0.5, 0.1], [0.0, 3.0, 3.0, 3.0, 3.0], [0.0, 3.0, 2.0, 1.0, 0.5]]),
        torch.tensor([[-5.0, 0.8, 0.1, -9.0, -9.0], [0.0, 0.5, 0.5, 0.5, 0.5], [0.0, 0.2, 0.1, 0.1, 0.1]]),
        torch.tensor([[1.0] * 5, [1.0] * 5, [1.0, 1.0, 0.0, 0.0, 0.0]]),
        torch.tensor(
            [[[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]], [[0, 4, 3, 2, 1], [0, 1, 4, 2, 3]], [[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]]],
            dtype=torch.float32,
        ),
    )
    torch.testing.assert_close(
        route,
        torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0], [0.0] * 5]),
        rtol=0,
        atol=0,
    )


def test_training_and_inference_correction_rules(correction_model):
    base = torch.tensor([[0.0, 0.4, 0.3, 0.2, 0.1], [20.0, 0.4, 0.3, 0.2, 0.1]], requires_grad=True)
    raw = torch.tensor([[0.4, -0.2, 0.1, 0.3, -0.1], [0.7, -0.4, 0.2, 0.1, -0.3]], requires_grad=True)
    pressure = torch.tensor([[0.0, 0.9, -0.4, 0.2, 0.5], [0.0, -0.3, 0.8, 0.2, 0.5]])
    legal = torch.ones_like(base)
    tie_ranks = torch.arange(5, dtype=torch.float32).repeat(2, 2, 1)

    # Training: z_base + Direct_route + (0.5 * tanh(raw) - mean), gradients flow only to raw.
    final = correction_model._apply_configured_correction_rule(base, raw, pressure, legal, tie_ranks)
    route = select_top2_low_pressure(base, pressure, legal, tie_ranks)
    ref_raw = raw.detach().clone().requires_grad_()
    expected = base.detach() + DIRECT_BONUS_SCALE * route + bounded_centered_residual(ref_raw)
    torch.testing.assert_close(final, expected, rtol=0, atol=0)
    F.cross_entropy(final, torch.tensor([1, 2]), reduction="sum").backward()
    F.cross_entropy(expected, torch.tensor([1, 2]), reduction="sum").backward()
    torch.testing.assert_close(raw.grad, ref_raw.grad, rtol=0, atol=0)
    assert base.grad is None

    zero_out = correction_model._apply_configured_correction_rule(
        base.detach(), torch.zeros_like(base), pressure, legal, tie_ranks
    )
    torch.testing.assert_close(zero_out, base.detach() + DIRECT_BONUS_SCALE * route, rtol=0, atol=0)

    # Inference: strict entropy gate H > 0.01 and raw correction without Direct_route or tanh.
    entropy = torch.tensor([0.0, 0.009999, 0.01, 0.010001], dtype=torch.float64)
    assert torch.equal(InferenceCorrection.gate(entropy), torch.tensor([[False], [False], [False], [True]]))

    correction_model.eval()
    correction_model.inference_correction = InferenceCorrection()
    raw_large = torch.tensor([[2.0, -1.0, 0.0, 4.0, -3.0], [1.0, 2.0, 3.0, 4.0, 5.0]])
    actual = correction_model._apply_configured_correction_rule(base.detach(), raw_large, *_routing_inputs(2))
    torch.testing.assert_close(actual[0], base.detach()[0] + raw_large[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], base.detach()[1], rtol=0, atol=0)

    correction_model.train(True)
    with pytest.raises(RuntimeError, match="training"):
        correction_model._apply_configured_correction_rule(base.detach(), raw_large, *_routing_inputs(2))


# --- Full EPOM-L + ARPE architecture tests (skipped if EPOM-L weights absent) ---


def test_full_model_parameters_independent_gradients_and_zero_init(full_model):
    model, batch, cfg = full_model
    actor = (model.actor_trace_encoder, model.trace_fusion_head, model.trace_multiplier_head)
    critic = (model.critic_trace_encoder, model.critic_fusion_head, model.trace_value_head)
    actor_params = [p for m in actor for p in m.parameters()]
    critic_params = [p for m in critic for p in m.parameters()]
    assert sum(p.numel() for p in actor_params) == 303_333
    assert sum(p.numel() for p in critic_params) == 302_305
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 605_638
    assert {id(p) for p in actor_params}.isdisjoint(id(p) for p in critic_params)
    assert model.head_extra_size == 84
    assert not list(model.named_buffers(recurse=False))

    # Zero-initialized residual head adds only Direct_route.
    nn.init.zeros_(model.trace_multiplier_head[-1].weight)
    nn.init.zeros_(model.trace_multiplier_head[-1].bias)
    captured = {}
    hook = model.action_parameterization.register_forward_hook(lambda _m, _i, out: captured.update(base=out[0].detach()))
    try:
        outputs = model(batch, torch.zeros(len(batch["obs"]), cfg.hidden_size))
    finally:
        hook.remove()
    pressure = model.centered_trace_candidates(batch["tau"].float())
    legal = (model.centered_trace_candidates(batch["tau_free_mask"]) > 0.5).to(pressure.dtype)
    route = select_top2_low_pressure(captured["base"], pressure, legal, batch["bonus_tie_ranks"].to(pressure.dtype))
    torch.testing.assert_close(outputs["action_logits"], captured["base"] + DIRECT_BONUS_SCALE * route, rtol=0, atol=0)

    # Actor and critic gradients stay strictly isolated from each other and frozen EPOM-L.
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.trace_multiplier_head[-1].weight.normal_(0.0, 0.01)
    actor_tau = torch.randn(4, 1, 11, 11, requires_grad=True)
    critic_tau = torch.randn(4, 1, 11, 11, requires_grad=True)
    hidden = torch.randn(4, 512, requires_grad=True)
    logits = torch.zeros(4, 5, requires_grad=True)
    fusion = model.compose_paper_entropy_fusion_input(model.actor_trace_encoder(actor_tau), hidden, logits)
    raw = model.trace_multiplier_head(model.trace_fusion_head(fusion))
    adjusted = model._apply_configured_correction_rule(logits.detach(), raw, *_routing_inputs(4))
    values = model._critic_values(hidden, model.critic_trace_encoder(critic_tau), logits)
    F.cross_entropy(adjusted, torch.tensor([0, 1, 2, 3])).backward()
    assert actor_tau.grad is not None and critic_tau.grad is None
    model.zero_grad(set_to_none=True)
    actor_tau.grad = None
    values.square().mean().backward()
    assert actor_tau.grad is None and critic_tau.grad is not None
    assert all(p.grad is None for m in model._frozen_base_modules for p in m.parameters())


def test_packed_rollout_and_metadata_free_inference(full_model):
    model, batch, cfg = full_model
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.trace_multiplier_head[-1].weight.normal_(0.0, 0.01)

    observations = TensorDict({k: v[:9] for k, v in batch.items()})
    head = model.forward_head(observations).reshape(3, 3, -1)
    packed_head = pack_padded_sequence(head, torch.tensor([3, 1, 2]), enforce_sorted=False)
    states = torch.zeros(3, get_rnn_size(cfg))
    packed_core, new_states = model.forward_core(packed_head, states)
    assert isinstance(packed_core, PackedSequence) and packed_core.data.shape == (6, 512 + 84)
    torch.testing.assert_close(packed_core.data[:, -84:], packed_head.data[:, -84:])

    result = model.forward_tail(packed_core.data, values_only=False, sample_actions=False)
    (F.cross_entropy(result["action_logits"], torch.arange(6) % 5) + result["values"].square().mean()).backward()
    for mod in (model.actor_trace_encoder, model.critic_trace_encoder, model.trace_fusion_head, model.critic_fusion_head, model.trace_multiplier_head, model.trace_value_head):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in mod.parameters())
    assert all(p.grad is None for m in model._frozen_base_modules for p in m.parameters())

    # Inference output is invariant to whether training routing metadata is supplied.
    infer_obs = TensorDict({k: batch[k][:2] for k in ("obs", "xy", "target_xy", "tau")})
    infer_states = torch.zeros(2, get_rnn_size(cfg))
    model.eval()
    model.inference_correction = InferenceCorrection()
    try:
        with torch.no_grad():
            expected = model(infer_obs, infer_states)
            infer_obs["tau_free_mask"] = batch["tau_free_mask"][:2]
            infer_obs["bonus_tie_ranks"] = batch["bonus_tie_ranks"][:2]
            actual = model(infer_obs, infer_states)
    finally:
        del model.inference_correction
        model.train(True)
    for key in ("action_logits", "values"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


# --- ARPE runtime loader & lifecycle ---


@pytest.fixture
def arpe_runtime(tmp_path, monkeypatch):
    artifact = ARPEWeights.from_mapping(
        {
            "weights_path": "run",
            "checkpoint_path": "run/checkpoint_p0/selected.pth",
            "base_weights_path": "base",
            "base_checkpoint_path": "base/checkpoint_p0/selected.pth",
        },
        tmp_path,
    )
    artifact.checkpoint_path.parent.mkdir(parents=True)
    config_path = artifact.weights_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "full_config": {
                    "experiment_settings": {"epom_base_weights_path": "saved-base"},
                    "environment": {"tau_radius": 5, "tau_rho": 0.1, "grid_memory_obs_radius": 7},
                }
            }
        ),
        encoding="utf-8",
    )
    model = nn.Linear(2, 5)
    model.model_to_device = Mock(side_effect=model.to)
    torch.save({"model": model.state_dict()}, artifact.checkpoint_path)
    create_actor = Mock(return_value=model)
    monkeypatch.setattr(arpe_module, "register_custom_components", Mock())
    monkeypatch.setattr(
        arpe_module,
        "validate_config",
        Mock(side_effect=lambda cfg: (None, SimpleNamespace(env="POMAPF-EPOM-ST-v0", full_config=cfg))),
    )
    monkeypatch.setattr(arpe_module, "create_actor_critic", create_actor)
    return SimpleNamespace(artifact=artifact, model=model, create_actor=create_actor, config_path=config_path)


def test_arpe_direct_loading_strictness_and_memory_lifecycle(arpe_runtime, tmp_path):
    rt = arpe_runtime
    adapter = ARPE(rt.artifact, seed=17, device="cpu")
    assert not adapter.ppo.training
    assert all(not p.requires_grad for p in adapter.ppo.parameters())
    assert isinstance(adapter.ppo.inference_correction, InferenceCorrection)
    _, obs_space, act_space = rt.create_actor.call_args.args
    assert obs_space["obs"].shape == (3, 15, 15) and obs_space["tau"].shape == (1, 11, 11)
    assert isinstance(act_space, gym.spaces.Discrete) and act_space.n == 5

    # External checkpoint path works; missing explicit checkpoint never falls back to best_*.pth.
    external = tmp_path / "ext" / "checkpoint.pth"
    external.parent.mkdir(parents=True)
    ones = {k: torch.ones_like(v) for k, v in rt.model.state_dict().items()}
    torch.save({"model": ones}, external)
    ext_adapter = ARPE(replace(rt.artifact, checkpoint_path=external), seed=0, device="cpu")
    torch.testing.assert_close(ext_adapter.ppo.weight, ones["weight"])

    torch.save({"model": rt.model.state_dict()}, rt.artifact.checkpoint_path.parent / "best_0001.pth")
    with pytest.raises(FileNotFoundError):
        ARPE(replace(rt.artifact, checkpoint_path=rt.artifact.checkpoint_path.parent / "missing.pth"), seed=0, device="cpu")

    # Incomplete state dict fails strict=True; bad tau_radius fails before model creation.
    torch.save({"model": {"weight": rt.model.weight.detach().clone()}}, rt.artifact.checkpoint_path)
    with pytest.raises(RuntimeError, match="Missing key"):
        ARPE(rt.artifact, seed=0, device="cpu")
    payload = json.loads(rt.config_path.read_text(encoding="utf-8"))
    payload["full_config"]["environment"]["tau_radius"] = None
    rt.config_path.write_text(json.dumps(payload), encoding="utf-8")
    rt.create_actor.reset_mock()
    with pytest.raises(RuntimeError, match="tau_radius"):
        ARPE(rt.artifact, seed=0, device="cpu")
    rt.create_actor.assert_not_called()

    # after_reset replays RNG and clears memory; after_step clears only when all agents are done.
    adapter.aco.configure(3, 3)
    adapter.after_reset()
    expected_np = adapter._numpy_rng.random(4)
    adapter.rnn_states = torch.ones(2, 3)
    adapter.aco.tau.fill(2.0)
    adapter.aco.prev_positions = np.array([[1, 1]])
    adapter.grid_memory.memories = [object()]
    adapter.after_step([True, False])
    assert adapter.rnn_states is not None and np.all(adapter.aco.tau == 2.0)
    adapter.after_step([True, True])
    assert adapter.rnn_states is None and not adapter.aco.tau.any()
    adapter.after_reset()
    np.testing.assert_array_equal(adapter._numpy_rng.random(4), expected_np)
