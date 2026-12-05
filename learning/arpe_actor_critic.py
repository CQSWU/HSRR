from __future__ import annotations

from pathlib import Path
import torch
from sample_factory.algo.utils.action_distributions import get_action_distribution
from sample_factory.algo.utils.tensor_dict import TensorDict
from sample_factory.model.actor_critic import ActorCriticSharedWeights
from sample_factory.model.encoder import ResBlock
from torch import nn
from torch.nn.utils.rnn import PackedSequence

from pomapf_env.trace import TIE_KEY

ENTROPY_EPS = 1e-10
MOVES = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
DIRECT_BONUS_SCALE = 1.0
RESIDUAL_SCALE = 0.5


def bounded_centered_residual(raw: torch.Tensor) -> torch.Tensor:
    """Apply 0.5 * tanh(raw) and subtract the action-wise mean."""
    if raw.ndim != 2 or raw.shape[-1] != 5:
        raise ValueError("raw correction must have shape [B,5]")
    bounded = RESIDUAL_SCALE * torch.tanh(raw)
    return bounded - bounded.mean(dim=-1, keepdim=True)


def select_top2_low_pressure(
    logits: torch.Tensor,
    pressure: torch.Tensor,
    legal: torch.Tensor,
    tie_ranks: torch.Tensor,
) -> torch.Tensor:
    """Select the lower-pressure move among the top-2 legal non-wait actions."""
    if logits.ndim != 2 or logits.shape[-1] != 5:
        raise ValueError("logits must have shape [B,5]")
    if pressure.shape != logits.shape or legal.shape != logits.shape:
        raise ValueError("pressure and legal must match logits [B,5]")
    if tie_ranks.shape != (logits.shape[0], 2, 5):
        raise ValueError("bonus_tie_ranks must have shape [B,2,5]")
    with torch.no_grad():
        z, p, ranks = logits.detach(), pressure.detach(), tie_ranks.detach()
        moves = (legal.detach() > 0.5).clone()
        moves[:, 0] = False
        scores = torch.where(moves, z, -torch.inf)
        first = torch.where(
            moves & (scores == scores.max(dim=-1, keepdim=True).values), ranks[:, 0], -1.0
        ).argmax(dim=-1, keepdim=True)
        remaining = moves.scatter(1, first, False)
        scores = torch.where(remaining, z, -torch.inf)
        second = torch.where(
            remaining & (scores == scores.max(dim=-1, keepdim=True).values), ranks[:, 0], -1.0
        ).argmax(dim=-1, keepdim=True)
        top2 = torch.zeros_like(moves).scatter(1, first, True).scatter(1, second, True) & moves
        pressures = torch.where(top2, p, torch.inf)
        winner = torch.where(
            top2 & (pressures == pressures.min(dim=-1, keepdim=True).values), ranks[:, 1], -1.0
        ).argmax(dim=-1, keepdim=True)
        route = torch.zeros_like(z).scatter(1, winner, 1.0)
        return route * (moves.sum(dim=-1, keepdim=True) >= 2).to(z.dtype)


class InferenceCorrection:
    """Deployment entropy-gated raw correction: z_base + I(H > 0.01) * raw."""

    @staticmethod
    def gate(entropy):
        return (entropy > 0.01).unsqueeze(-1)

    def apply(self, base_logits, residual, entropy):
        return base_logits + self.gate(entropy).to(base_logits) * residual


class TraceEncoder(nn.Module):
    OUTPUT_SIZE = 32
    TRACE_SIZE = 11

    def __init__(self, cfg):
        super().__init__()
        channels = 32
        self.network = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            ResBlock(cfg, channels, channels),
            ResBlock(cfg, channels, channels),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(channels * self.TRACE_SIZE * self.TRACE_SIZE, self.OUTPUT_SIZE),
            nn.ReLU(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if tuple(inputs.shape[1:]) != (1, self.TRACE_SIZE, self.TRACE_SIZE):
            raise ValueError(f"TraceEncoder requires [B,1,11,11], got {tuple(inputs.shape)}.")
        return self.network(inputs)


class ARPEActorCritic(ActorCriticSharedWeights):
    NUM_ACTIONS = 5
    TRAINABLE_PREFIXES = (
        "actor_trace_encoder.",
        "trace_fusion_head.",
        "trace_multiplier_head.",
        "critic_trace_encoder.",
        "critic_fusion_head.",
        "trace_value_head.",
    )

    def __init__(self, model_factory, obs_space, action_space, cfg):
        if not cfg.actor_critic_share_weights:
            raise ValueError("ARPE requires shared base weights.")
        if "tau" not in obs_space.spaces or tuple(obs_space["tau"].shape) != (1, 11, 11):
            raise ValueError("ARPE requires a [1,11,11] tau observation.")
        obs_shape = tuple(obs_space["obs"].shape)
        if len(obs_shape) != 3 or obs_shape[-2] != obs_shape[-1] or obs_shape[-1] % 2 != 1 or obs_shape[-1] < 11:
            raise ValueError(f"ARPE requires an odd square obs >= 11x11, got {obs_shape}.")
        if "tau_free_mask" in obs_space.spaces and tuple(obs_space["tau_free_mask"].shape) != (1, 11, 11):
            raise ValueError("tau_free_mask must have shape [1,11,11].")
        if TIE_KEY in obs_space.spaces and tuple(obs_space[TIE_KEY].shape) != (2, 5):
            raise ValueError("bonus_tie_ranks must have shape [2,5].")
        if getattr(action_space, "n", None) != self.NUM_ACTIONS:
            raise ValueError(f"Expected five discrete actions, got {action_space}.")

        super().__init__(model_factory, obs_space, action_space, cfg)
        self.core_out_size = int(self.core.get_out_size())
        if self.core_out_size != 512:
            raise ValueError("ARPE requires the 512D EPOM hidden state.")

        # Actor and critic use separate trace encoders and fusion heads.
        self.actor_trace_encoder = TraceEncoder(cfg)
        self.critic_trace_encoder = TraceEncoder(cfg)
        self.critic_fusion_head = nn.Sequential(nn.Linear(549, 256), nn.ReLU())
        self.trace_value_head = nn.Linear(256, 1)
        self.trace_fusion_head = nn.Sequential(nn.Linear(549, 256), nn.ReLU())
        self.trace_multiplier_head = nn.Sequential(nn.Linear(256, self.NUM_ACTIONS))
        for module in (
            self.actor_trace_encoder,
            self.trace_multiplier_head,
            self.trace_value_head,
            self.trace_fusion_head,
            self.critic_trace_encoder,
            self.critic_fusion_head,
        ):
            module.apply(self.initialize_weights)
        # Start with zero learned residual so initial training follows z_base + Direct_route.
        nn.init.zeros_(self.trace_multiplier_head[-1].weight)
        nn.init.zeros_(self.trace_multiplier_head[-1].bias)

        self._load_and_freeze_base(cfg.full_config["experiment_settings"])
        self.actor_trace_embedding_size = TraceEncoder.OUTPUT_SIZE
        self.critic_trace_embedding_size = TraceEncoder.OUTPUT_SIZE
        self.head_extra_size = 2 * self.NUM_ACTIONS + 2 * TraceEncoder.OUTPUT_SIZE + 10

    def _load_and_freeze_base(self, settings):
        directory = Path(settings["epom_base_weights_path"]).expanduser()
        if not directory.is_absolute():
            directory = Path(__file__).resolve().parents[1] / directory
        checkpoint_path = getattr(self.cfg, "base_checkpoint_path", None)
        if checkpoint_path is None:
            checkpoints = sorted(
                p for p in (directory / "checkpoint_p0").glob("*.pth") if not p.name.startswith("best_")
            )
            if not checkpoints:
                raise FileNotFoundError(f"No checkpoint under {directory}.")
            checkpoint_path = checkpoints[-1]
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        incompatible = self.load_state_dict(checkpoint["model"], strict=False)
        missing = [k for k in incompatible.missing_keys if not k.startswith(self.TRAINABLE_PREFIXES)]
        if missing or incompatible.unexpected_keys:
            raise RuntimeError(
                f"EPOM checkpoint mismatch: missing={missing}, unexpected={incompatible.unexpected_keys}"
            )
        self._frozen_base_modules = tuple(
            m
            for m in (
                self.encoder,
                self.core,
                self.decoder,
                self.action_parameterization,
                self.critic_linear,
                getattr(self, "obs_normalizer", None),
                getattr(self, "returns_normalizer", None),
            )
            if m is not None
        )
        for module in self._frozen_base_modules:
            module.eval()
            for param in module.parameters():
                param.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        for module in getattr(self, "_frozen_base_modules", ()):
            module.eval()
        return self

    @staticmethod
    def _base_entropy(logits):
        probs = torch.softmax(logits, dim=-1)
        return -(probs * torch.log(probs + ENTROPY_EPS)).sum(-1)

    @staticmethod
    def _packed_like(reference, data):
        return PackedSequence(
            data, reference.batch_sizes, reference.sorted_indices, reference.unsorted_indices
        )

    @staticmethod
    def centered_trace_candidates(grid: torch.Tensor) -> torch.Tensor:
        """Extract the 5 candidate-action values around the center of a [B, C, H, W] grid."""
        centre = grid.shape[-1] // 2
        return torch.stack([grid[:, 0, centre + dx, centre + dy] for dx, dy in MOVES], dim=-1)

    @staticmethod
    def compose_paper_entropy_fusion_input(
        trace_feature: torch.Tensor,
        frozen_hidden: torch.Tensor,
        base_logits: torch.Tensor,
    ) -> torch.Tensor:
        batch = trace_feature.shape[0]
        if (
            tuple(trace_feature.shape) != (batch, 32)
            or tuple(frozen_hidden.shape) != (batch, 512)
            or tuple(base_logits.shape) != (batch, 5)
        ):
            raise ValueError("Fusion expects trace32 + h512 + z5.")
        return torch.cat([trace_feature, frozen_hidden.detach(), base_logits.detach()], dim=-1)

    def forward_head(self, normalized_obs_dict):
        with torch.no_grad():
            base_context = self.encoder(normalized_obs_dict)
        tau = normalized_obs_dict["tau"].float()
        pressure = self.centered_trace_candidates(tau.detach())
        if "tau_free_mask" in normalized_obs_dict:
            legal = (self.centered_trace_candidates(normalized_obs_dict["tau_free_mask"].detach()) > 0.5).to(tau.dtype)
        else:
            legal = (self.centered_trace_candidates(normalized_obs_dict["obs"].detach()) < 0.5).to(tau.dtype)
        if TIE_KEY in normalized_obs_dict:
            ranks = normalized_obs_dict[TIE_KEY].detach().to(tau.dtype)
            if ranks.shape != (tau.shape[0], 2, 5):
                raise ValueError("Stored routing rankings must have shape [B,2,5].")
        elif getattr(self, "inference_correction", None) is not None:
            ranks = tau.new_zeros((tau.shape[0], 2, 5))
        else:
            raise ValueError("ARPE training requires bonus_tie_ranks in observations.")
        actor_trace = self.actor_trace_encoder(tau)
        critic_trace = self.critic_trace_encoder(tau)
        return torch.cat(
            [base_context.detach(), pressure, legal, actor_trace, critic_trace, ranks.flatten(1)],
            dim=-1,
        )

    def forward_core(self, head_output, rnn_states):
        packed = isinstance(head_output, PackedSequence)
        data = head_output.data if packed else head_output
        context, extras = data[:, : -self.head_extra_size], data[:, -self.head_extra_size :]
        if packed:
            context = self._packed_like(head_output, context)
        with torch.no_grad():
            core_output, new_states = self.core(context, rnn_states)
        hidden = core_output.data if packed else core_output
        combined = torch.cat([hidden.detach(), extras], dim=-1)
        return (self._packed_like(core_output, combined) if packed else combined), new_states

    def _split_core(self, core_output):
        hidden, pressure, legal, actor_trace, critic_trace, flat_ranks = core_output.split(
            (self.core_out_size, 5, 5, 32, 32, 10), dim=-1
        )
        return hidden, pressure, legal, actor_trace, critic_trace, flat_ranks.reshape(-1, 2, 5)

    def _critic_values(self, hidden: torch.Tensor, critic_trace: torch.Tensor, base_logits: torch.Tensor):
        features = self.compose_paper_entropy_fusion_input(critic_trace, hidden, base_logits)
        return self.trace_value_head(self.critic_fusion_head(features)).squeeze(-1)

    def _apply_configured_correction_rule(
        self, base_logits, raw_correction, pressure=None, legal=None, tie_ranks=None
    ):
        base_logits = base_logits.detach()
        inference = getattr(self, "inference_correction", None)
        if inference is not None:
            if self.training:
                raise RuntimeError("Inference correction must not be used for training.")
            return inference.apply(base_logits, raw_correction, self._base_entropy(base_logits))
        if pressure is None or legal is None or tie_ranks is None:
            raise ValueError("Training correction requires pressure, legal, and tie_ranks.")
        route = select_top2_low_pressure(base_logits, pressure, legal, tie_ranks)
        return base_logits + DIRECT_BONUS_SCALE * route + bounded_centered_residual(raw_correction)

    def forward_tail(self, core_output, values_only: bool, sample_actions: bool):
        if isinstance(core_output, PackedSequence):
            raise TypeError("Sample Factory must unpack PackedSequence before tail.")
        hidden, pressure, legal, actor_trace, critic_trace, ranks = self._split_core(core_output)
        with torch.no_grad():
            base_logits, _ = self.action_parameterization(self.decoder(hidden))
        base_logits = base_logits.detach()
        result = TensorDict(values=self._critic_values(hidden, critic_trace, base_logits))
        if values_only:
            return result

        fusion_input = self.compose_paper_entropy_fusion_input(actor_trace, hidden, base_logits)
        raw_correction = self.trace_multiplier_head(self.trace_fusion_head(fusion_input))
        final_logits = self._apply_configured_correction_rule(
            base_logits, raw_correction, pressure, legal, ranks
        )
        self.last_action_distribution = get_action_distribution(self.action_space, final_logits)
        result["action_logits"] = final_logits
        self._maybe_sample_actions(sample_actions, result)
        return result

    def act_logits(self, normalized_obs_dict, rnn_states):
        """Actor-only deployment forward pass (skips critic trace/value branches)."""
        inference = getattr(self, "inference_correction", None)
        if inference is None or self.training:
            out = self.forward(normalized_obs_dict, rnn_states)
            return out["action_logits"], out["new_rnn_states"]
        base_context = self.encoder(normalized_obs_dict)
        hidden, new_states = self.core(base_context, rnn_states)
        base_logits, _ = self.action_parameterization(self.decoder(hidden))
        actor_trace = self.actor_trace_encoder(normalized_obs_dict["tau"].float())
        fusion_input = self.compose_paper_entropy_fusion_input(actor_trace, hidden, base_logits)
        raw_correction = self.trace_multiplier_head(self.trace_fusion_head(fusion_input))
        final_logits = inference.apply(base_logits, raw_correction, self._base_entropy(base_logits))
        return final_logits, new_states
