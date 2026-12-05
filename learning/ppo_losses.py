from __future__ import annotations

from collections.abc import Callable
from threading import RLock
from typing import Any

import torch

_PATCH_ATTRIBUTE = "_hsrr_switcher_actor_mask_patch"
_STD_MEAN_PATCH_LOCK = RLock()


class _DegenerateStdMeanTorchProxy:
    def __init__(self, base: Any):
        self._base = base

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def std_mean(self, inputs, *args, **kwargs):
        if not args and not kwargs and inputs.numel() <= 1:
            if inputs.numel() == 1:
                return self._base.std_mean(inputs, correction=0)
            zero = inputs.new_zeros(())
            return zero, zero
        return self._base.std_mean(inputs, *args, **kwargs)


def _invalid_count(valids: torch.Tensor) -> int:
    return int(valids.numel() - valids.sum().item())


def _switch_allowed_mask(mb: Any) -> torch.Tensor:
    # Train branch selection only when candidates differ and the planner does not wait.
    actions = mb.normalized_obs["aoreplan_action"]
    candidate_actions = mb.normalized_obs["caar_action"]
    if actions.ndim != 2 or actions.shape[-1] != 5 or candidate_actions.shape != actions.shape:
        raise ValueError("Switcher expects matching [N,5] one-hot action tensors.")
    planner_actions = torch.argmax(actions, dim=-1)
    return planner_actions.ne(0) & planner_actions.ne(torch.argmax(candidate_actions, dim=-1))


def _call_with_valid_guard(original: Callable, learner: Any, mb: Any, num_invalids: int):
    valid_count = int(mb.valids.bool().sum().item())
    if valid_count >= 2:
        return original(learner, mb, num_invalids)
    if valid_count == 0:
        raise RuntimeError(
            "Sample Factory produced a minibatch with zero valid samples; "
            "rejected before loss evaluation to avoid NaN and optimizer-state drift."
        )
    # Guard single-element std_mean so advantage normalization does not produce NaN.
    fn_globals = original.__globals__
    with _STD_MEAN_PATCH_LOCK:
        base_torch = fn_globals.get("torch")
        if base_torch is None or not hasattr(base_torch, "std_mean"):
            raise RuntimeError("Upstream loss function has no torch.std_mean binding.")
        fn_globals["torch"] = _DegenerateStdMeanTorchProxy(base_torch)
        try:
            return original(learner, mb, _invalid_count(mb.valids.bool()))
        finally:
            fn_globals["torch"] = base_torch


def _build_switcher_calculate_losses(original: Callable) -> Callable:
    def patched(self, mb, num_invalids):
        if getattr(self.cfg, "encoder_custom", None) != "switcher":
            return _call_with_valid_guard(original, self, mb, num_invalids)
        if self.cfg.use_rnn or self.cfg.with_vtrace or self.cfg.normalize_input:
            raise RuntimeError(
                "Switcher actor masking requires use_rnn=false, with_vtrace=false, normalize_input=false."
            )

        original_valids = mb.valids
        full_valids = original_valids.bool()
        switch_allowed = _switch_allowed_mask(mb)
        if switch_allowed.shape != full_valids.shape:
            raise ValueError("Switcher action mask and validity mask shapes differ.")

        actor_valids = full_valids & switch_allowed
        full_invalids = _invalid_count(full_valids)
        actor_count = int(actor_valids.sum().item())

        if actor_count >= 2:
            mb.valids = actor_valids
            try:
                losses = _call_with_valid_guard(original, self, mb, _invalid_count(actor_valids))
            finally:
                mb.valids = original_valids
        else:
            losses = _call_with_valid_guard(original, self, mb, full_invalids)

        dist, policy_loss, exploration_loss, kl_old, kl_loss, _, summaries = losses
        values = summaries["values"].squeeze(-1)
        # Keep all valid timesteps for value learning, including rule-controlled ones.
        value_loss = self._value_loss(
            values, mb["values"], mb.returns, self.cfg.ppo_clip_value, full_valids, full_invalids
        )

        if actor_count < 2:
            zero = summaries["values"].sum() * 0.0
            policy_loss = exploration_loss = kl_loss = zero
            kl_old = zero.detach().reshape(1)
            summaries = dict(
                summaries,
                adv=torch.zeros_like(summaries["adv"]),
                adv_mean=zero.detach(),
                adv_std=zero.detach(),
            )
        return dist, policy_loss, exploration_loss, kl_old, kl_loss, value_loss, summaries

    setattr(patched, _PATCH_ATTRIBUTE, True)
    patched._hsrr_original_calculate_losses = original
    return patched


def patch_switcher_learner_losses() -> None:
    from sample_factory.algo.learning.learner import Learner

    current = Learner._calculate_losses
    if not getattr(current, _PATCH_ATTRIBUTE, False):
        Learner._calculate_losses = _build_switcher_calculate_losses(current)
