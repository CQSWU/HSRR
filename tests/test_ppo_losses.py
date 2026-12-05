from contextlib import nullcontext
import inspect
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from sample_factory.algo.learning.learner import Learner
from sample_factory.utils.attr_dict import AttrDict

from learning.ppo_losses import _build_switcher_calculate_losses


class _FakeLearner:
    def __init__(self, encoder_custom="switcher"):
        self.cfg = SimpleNamespace(
            encoder_custom=encoder_custom,
            use_rnn=False,
            with_vtrace=False,
            normalize_input=False,
            ppo_clip_value=0.2,
        )
        self.actor_weight = torch.nn.Parameter(torch.tensor(0.25))
        self.critic_weight = torch.nn.Parameter(torch.tensor(0.0))

    def _value_loss(self, new_values, old_values, target, clip_value, valids, num_invalids):
        del old_values, clip_value, num_invalids
        return ((new_values - target).square())[valids].mean()


def _upstream_like_losses(self, mb, num_invalids):
    del num_invalids
    valids = mb.valids
    adv_std, adv_mean = torch.std_mean(mb.advantages[valids])
    adv = (mb.advantages - adv_mean) / torch.clamp_min(adv_std, 1e-7)
    policy_loss = -(self.actor_weight * adv * mb.actor_signal)[valids].mean()
    zero = self.actor_weight * 0.0
    values = self.critic_weight * mb.critic_features
    value_loss = self._value_loss(values, mb["values"], mb.returns, self.cfg.ppo_clip_value, valids, 0)
    summaries = {"ratio": torch.ones_like(mb.advantages), "values": values.unsqueeze(-1), "adv": adv, "adv_std": adv_std, "adv_mean": adv_mean}
    return object(), policy_loss, zero, torch.zeros(int(valids.sum().item())), zero, value_loss, summaries


_PATCHED = _build_switcher_calculate_losses(_upstream_like_losses)


def _one_hot(actions):
    return torch.nn.functional.one_hot(torch.as_tensor(actions), num_classes=5).float()


def _batch(actions, advantages, actor_signal, returns, valids=None, caar_actions=None):
    n = len(actions)
    return AttrDict(
        normalized_obs={
            "aoreplan_action": _one_hot(actions),
            "caar_action": _one_hot([0] * n if caar_actions is None else caar_actions),
        },
        valids=torch.ones(n, dtype=torch.bool) if valids is None else torch.as_tensor(valids, dtype=torch.bool),
        advantages=torch.as_tensor(advantages, dtype=torch.float32),
        actor_signal=torch.as_tensor(actor_signal, dtype=torch.float32),
        critic_features=torch.ones(n, dtype=torch.float32),
        values=torch.zeros(n, dtype=torch.float32),
        returns=torch.as_tensor(returns, dtype=torch.float32),
    )


def test_switcher_masks_wait_and_same_actions_while_training_full_critic():
    # Wait and same-action rows are excluded from actor loss & advantage stats, kept for critic.
    learner = _FakeLearner()
    batch = _batch(
        actions=[0, 1, 2, 4, 3],
        caar_actions=[2, 4, 2, 1, 3],
        advantages=[1000.0, 1.0, -1000.0, 3.0, 50000.0],
        actor_signal=[9.0, 1.0, -7.0, -1.0, 20.0],
        returns=[1.0, 2.0, 3.0, 4.0, 5.0],
    )
    orig_valids = batch.valids
    losses = _PATCHED(learner, batch, 0)
    grad = torch.autograd.grad(losses[1], learner.actor_weight)[0]

    ref = _FakeLearner()
    ref_losses = _PATCHED(ref, _batch([1, 4], [1.0, 3.0], [1.0, -1.0], [2.0, 4.0]), 0)
    ref_grad = torch.autograd.grad(ref_losses[1], ref.actor_weight)[0]
    assert torch.equal(losses[1], ref_losses[1]) and torch.equal(grad, ref_grad)
    assert losses[6]["adv_mean"].item() == 2.0
    assert torch.allclose(losses[6]["adv_std"], torch.tensor(2.0).sqrt())
    assert losses[5].item() == 11.0
    assert batch.valids is orig_valids and batch.valids.all()


@pytest.mark.parametrize(
    "actions,caar_actions",
    [([0], [0]), ([1], [1]), ([1, 2, 3], [1, 2, 3]), ([0, 1, 2], [4, 1, 3])],
)
def test_fewer_than_two_real_choices_zeroes_actor_but_keeps_critic(actions, caar_actions):
    learner = _FakeLearner()
    n = len(actions)
    losses = _PATCHED(learner, _batch(actions, [123.0] * n, [99.0] * n, [2.0] * n, caar_actions=caar_actions), 0)
    total = sum(losses[i] for i in (1, 2, 4, 5))
    actor_g, critic_g = torch.autograd.grad(total, (learner.actor_weight, learner.critic_weight), allow_unused=True)
    assert torch.isfinite(total)
    assert all(losses[i].item() == 0.0 for i in (1, 2, 4))
    assert actor_g is None or actor_g.item() == 0.0
    assert critic_g.item() == -4.0
    assert losses[6]["adv_mean"].item() == 0.0 and losses[6]["adv_std"].item() == 0.0


def test_non_switcher_upstream_parity_and_singleton_guard():
    # Two valid rows stay bitwise identical to upstream.
    batch2 = _batch([1, 2, 3], [1.25, 999.0, -0.75], [0.5, 7.0, -2.0], [2.0, 100.0, -3.0], [True, False, True])
    p_res = _PATCHED(_FakeLearner("epom_trace_context"), batch2, 1)
    r_res = _upstream_like_losses(_FakeLearner("epom_trace_context"), batch2, 1)
    for i in (1, 2, 3, 4, 5):
        assert torch.equal(p_res[i], r_res[i])

    # Single valid row uses zero population std without NaN.
    learner1 = _FakeLearner("epom_trace_context")
    batch1 = _batch([1, 2, 3], [1000.0, 7.5, -1000.0], [9.0, 3.0, -7.0], [100.0, 2.0, -100.0], [False, True, False])
    losses = _PATCHED(learner1, batch1, 2)
    total = sum(losses[i] for i in (1, 2, 4, 5))
    actor_g, critic_g = torch.autograd.grad(total, (learner1.actor_weight, learner1.critic_weight), allow_unused=True)
    assert torch.isfinite(total) and losses[6]["adv_mean"].item() == 7.5 and losses[6]["adv_std"].item() == 0.0
    assert losses[1].item() == 0.0 and losses[5].item() == 4.0
    assert actor_g.item() == 0.0 and critic_g.item() == -4.0


@pytest.mark.parametrize("encoder_custom", ["switcher", "epom_trace_context"])
def test_zero_valid_rows_rejected_before_loss_evaluation(encoder_custom):
    learner = _FakeLearner(encoder_custom)
    batch = _batch([1, 2, 3], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [False, False, False])
    with pytest.raises(RuntimeError, match="zero valid samples.*optimizer-state drift"):
        _PATCHED(learner, batch, 3)


# --- Real Sample Factory Learner._calculate_losses integration ---


class _TinyDist:
    def __init__(self, logits):
        self.logits = logits

    def log_prob(self, actions):
        return torch.log_softmax(self.logits, dim=-1).gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)


class _TinyAC(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.actor_weight = torch.nn.Parameter(torch.tensor(0.2))
        self.critic_weight = torch.nn.Parameter(torch.tensor(0.1))
        self.action_space = object()
        self._dist = None

    def forward_head(self, obs):
        return obs["features"]

    def forward_core(self, h, rnn):
        return h, rnn

    def forward_tail(self, c, values_only, sample_actions):
        del values_only, sample_actions
        s = c.squeeze(-1)
        self._dist = _TinyDist(torch.stack([self.actor_weight * s, -self.actor_weight * s], dim=-1))
        return {"values": self.critic_weight * s}

    def action_distribution(self):
        return self._dist


class _ActualLearner:
    _policy_loss = staticmethod(Learner._policy_loss)
    _value_loss = Learner._value_loss

    def __init__(self, encoder_custom="epom_trace_context"):
        self.cfg = SimpleNamespace(
            encoder_custom=encoder_custom,
            normalize_input=False,
            recurrence=1,
            ppo_clip_ratio=0.1,
            ppo_clip_value=0.2,
            use_rnn=False,
            with_vtrace=False,
            value_loss_coeff=0.5,
        )
        self.timing = SimpleNamespace(add_time=lambda _name: nullcontext())
        self.actor_critic = _TinyAC()

    @staticmethod
    def exploration_loss_func(dist, valids, _num_invalids):
        p = torch.softmax(dist.logits, dim=-1)
        return 0.01 * (p * torch.log_softmax(dist.logits, dim=-1)).sum(dim=-1)[valids].mean()

    @staticmethod
    def kl_loss_func(_space, _old, dist, valids, _num_invalids):
        z = (dist.logits.sum(dim=-1) * 0.0)[valids]
        return z.detach(), z.mean()


def _unwrap_upstream():
    fn = Learner._calculate_losses
    while hasattr(fn, "_hsrr_original_calculate_losses"):
        fn = fn._hsrr_original_calculate_losses
    return fn


def test_real_sample_factory_singleton_and_switcher_masking():
    upstream = _unwrap_upstream()
    assert "torch.std_mean(masked_select(adv, valids, num_invalids))" in " ".join(inspect.getsource(upstream).split())
    guarded = _build_switcher_calculate_losses(upstream)

    # Singleton valid row under non-switcher path.
    learner = _ActualLearner("epom_trace_context")
    feats = torch.tensor([[1.0], [2.0], [3.0]])
    logits = torch.stack([0.2 * feats.squeeze(-1), -0.2 * feats.squeeze(-1)], dim=-1)
    single_mb = AttrDict(
        normalized_obs={"features": feats},
        valids=torch.tensor([False, True, False]),
        rnn_states=torch.zeros(3, 1),
        actions=torch.zeros(3, dtype=torch.long),
        log_prob_actions=torch.log_softmax(logits, dim=-1)[:, 0],
        advantages=torch.tensor([1000.0, 7.5, -1000.0]),
        returns=torch.tensor([100.0, 2.0, -100.0]),
        values=torch.zeros(3),
        action_logits=torch.zeros(3, 2),
    )
    losses = guarded(learner, single_mb, 2)
    assert all(torch.isfinite(losses[i]) for i in (1, 2, 4, 5))
    assert losses[6]["adv_std"].item() == 0.0 and losses[6]["adv_mean"].item() == 7.5

    # Switcher same-action masking with full critic loss.
    for same_only in (False, True):
        sw_learner = _ActualLearner("switcher")
        f6 = torch.arange(1.0, 7.0).unsqueeze(-1)
        actions = [0, 1, 2, 4, 3, 1]
        cand = actions if same_only else [4, 4, 2, 1, 3, 2]
        l6 = torch.stack([0.2 * f6.squeeze(-1), -0.2 * f6.squeeze(-1)], dim=-1)
        mb = AttrDict(
            normalized_obs={"features": f6, "aoreplan_action": _one_hot(actions), "caar_action": _one_hot(cand)},
            valids=torch.tensor([True, True, True, True, True, False]),
            rnn_states=torch.zeros(6, 1),
            actions=torch.zeros(6, dtype=torch.long),
            log_prob_actions=torch.log_softmax(l6, dim=-1)[:, 0],
            advantages=torch.tensor([1000.0, 1.0, -1000.0, 3.0, 50000.0, -90000.0]),
            returns=torch.arange(1.0, 7.0),
            values=torch.zeros(6),
            action_logits=l6,
        )
        res = guarded(sw_learner, mb, 1)
        expected_v = sw_learner._value_loss(0.1 * f6.squeeze(-1), mb["values"], mb.returns, 0.2, mb.valids, 1)
        assert torch.allclose(res[5], expected_v)
        ag = torch.autograd.grad(sum(res[i] for i in (1, 2, 4)), sw_learner.actor_critic.actor_weight, retain_graph=True, allow_unused=True)[0]
        cg = torch.autograd.grad(res[5], sw_learner.actor_critic.critic_weight)[0]
        assert torch.isfinite(cg) and cg.item() != 0.0
        if same_only:
            assert all(res[i].item() == 0.0 for i in (1, 2, 4)) and (ag is None or ag.item() == 0.0)
        else:
            assert res[6]["adv_mean"].item() == 2.0 and ag is not None and ag.item() != 0.0


def test_patch_installed_on_import_and_repaired_by_registration(monkeypatch):
    proc = subprocess.run(
        [sys.executable, "-c", "import train_arpe; from sample_factory.algo.learning.learner import Learner; assert getattr(Learner._calculate_losses, '_hsrr_switcher_actor_mask_patch', False)"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    import train_arpe

    monkeypatch.setattr(Learner, "_calculate_losses", _unwrap_upstream())
    monkeypatch.setattr(train_arpe, "_CUSTOM_COMPONENTS_REGISTERED", True)
    train_arpe.register_custom_components()
    assert getattr(Learner._calculate_losses, "_hsrr_switcher_actor_mask_patch", False)
