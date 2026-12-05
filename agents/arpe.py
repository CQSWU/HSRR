from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Mapping

import gymnasium as gym
import numpy as np
import torch
from sample_factory.algo.utils.rl_utils import prepare_and_normalize_obs
from sample_factory.algo.utils.tensor_dict import TensorDict
from sample_factory.model.actor_critic import create_actor_critic
from sample_factory.model.model_utils import get_rnn_size
from sample_factory.utils.utils import log

from agents.common import resolve_device
from learning.arpe_actor_critic import InferenceCorrection
from learning.config import Environment, checkpoint_experiment_config
from learning.grid_memory import MultipleGridMemory
from pomapf_env.trace import SharedTrace, global_positions
from train_arpe import register_custom_components, validate_config

TRACE_RADIUS = 5


def _arpe_observation_space(grid_memory_radius: int, tau_rho: float) -> gym.spaces.Dict:
    obs_size = 2 * int(grid_memory_radius) + 1
    tau_size = 2 * TRACE_RADIUS + 1
    pressure_bound = 1.0 / float(tau_rho)
    return gym.spaces.Dict(
        {
            "obs": gym.spaces.Box(0.0, 1.0, shape=(3, obs_size, obs_size), dtype=np.float32),
            "xy": gym.spaces.Box(-1024.0, 1024.0, shape=(2,), dtype=np.float32),
            "target_xy": gym.spaces.Box(-1024.0, 1024.0, shape=(2,), dtype=np.float32),
            "tau": gym.spaces.Box(
                -pressure_bound, pressure_bound, shape=(1, tau_size, tau_size), dtype=np.float32
            ),
        }
    )


@dataclass(frozen=True)
class ARPEWeights:
    project_root: Path
    weights_path: Path
    checkpoint_path: Path
    base_weights_path: Path
    base_checkpoint_path: Path

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object], project_root: Path) -> "ARPEWeights":
        root = Path(project_root).resolve()
        return cls(
            project_root=root,
            **{name: (root / str(mapping[name])).resolve() for name in cls._path_fields()},
        )

    @classmethod
    def from_json(cls, manifest_path: Path, project_root: Path) -> "ARPEWeights":
        path = Path(manifest_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"ARPE candidate manifest is missing: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("ARPE candidate manifest must be a JSON object.")
        return cls.from_mapping(payload, project_root)

    def as_dict(self) -> dict[str, object]:
        return {
            name: (
                path.relative_to(self.project_root).as_posix()
                if path.is_relative_to(self.project_root)
                else str(path)
            )
            for name in self._path_fields()
            for path in (getattr(self, name),)
        }

    @classmethod
    def _path_fields(cls):
        return [field.name for field in fields(cls) if field.name != "project_root"]


class ARPE:
    def __init__(self, artifact: ARPEWeights, *, seed: int, device: str):
        self.artifact = artifact
        self.seed = int(seed)
        register_custom_components()

        config = json.loads((artifact.weights_path / "config.json").read_text(encoding="utf-8"))
        runtime_config = deepcopy(config["full_config"])
        runtime_config["experiment_settings"]["epom_base_weights_path"] = str(artifact.base_weights_path)
        _, self.cfg = validate_config(checkpoint_experiment_config(runtime_config))
        self.cfg.base_checkpoint_path = str(artifact.base_checkpoint_path)

        env_cfg = Environment(**self.cfg.full_config["environment"])
        if env_cfg.tau_radius is None or int(env_cfg.tau_radius) != TRACE_RADIUS:
            raise RuntimeError(
                f"Runtime tau_radius disagrees with checkpoint config: {env_cfg.tau_radius} != {TRACE_RADIUS}"
            )
        self.grid_memory_radius = int(env_cfg.grid_memory_obs_radius)

        observation_space = _arpe_observation_space(self.grid_memory_radius, env_cfg.tau_rho)
        self.ppo = create_actor_critic(self.cfg, observation_space, gym.spaces.Discrete(5))
        self.device = resolve_device(str(device))
        if self.device.type == "mps":
            self.ppo.float()
        self.ppo.model_to_device(self.device)
        self.ppo.load_state_dict(self._load_checkpoint()["model"], strict=True)
        self.ppo.eval()
        self.ppo.requires_grad_(False)
        # Apply the inference entropy gate to the learned correction.
        self.ppo.inference_correction = InferenceCorrection()

        self.grid_memory = MultipleGridMemory()
        self.rnn_states = None
        self.aco = SharedTrace(rho=env_cfg.tau_rho)
        self.env = None
        self._numpy_rng = np.random.default_rng(self.seed)

    def _load_checkpoint(self):
        path = Path(self.artifact.checkpoint_path).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        self.checkpoint_path = path.resolve()
        log.info("Loading checkpoint: %s", self.checkpoint_path)
        return torch.load(
            self.checkpoint_path,
            map_location="cpu" if self.device.type == "mps" else self.device,
            weights_only=False,
        )

    def set_grid_config(self, grid_config) -> None:
        self.aco.configure_from_grid_config(grid_config, clear=True)

    def set_env(self, env) -> None:
        self.env = env
        grid_obstacles = getattr(getattr(env, "grid", None), "obstacles", None)
        if grid_obstacles is not None:
            self.aco.configure_from_obstacle_mask(np.asarray(grid_obstacles, dtype=bool), clear=True)

    def after_reset(self) -> None:
        torch.manual_seed(self.seed)
        self._clear_memory()
        self._numpy_rng = np.random.default_rng(self.seed)

    def _clear_memory(self) -> None:
        self.rnn_states = None
        self.aco.clear()
        self.grid_memory.clear()

    def _global_positions(self):
        return global_positions(getattr(self.env, "grid", None))

    def act(self, observations, rewards=None, dones=None, infos=None):
        observations = [
            {
                "obstacles": obs["obstacles"],
                "agents": obs["agents"],
                "xy": obs["xy"],
                "target_xy": obs["target_xy"],
            }
            for obs in observations
        ]
        num_agents = len(observations)
        self.grid_memory.update(observations)
        self.grid_memory.modify_observation(observations, self.grid_memory_radius)
        obs_radius = self.grid_memory_radius
        width = obs_radius * 2 + 1
        xy_arr = np.asarray([obs["xy"] for obs in observations], dtype=np.float32)
        target_arr = np.asarray([obs["target_xy"] for obs in observations], dtype=np.float32)
        spatial = np.empty((num_agents, 3, width, width), dtype=np.float32)
        spatial[:, 0] = np.asarray([obs["obstacles"] for obs in observations], dtype=np.float32)
        spatial[:, 1] = np.asarray([obs["agents"] for obs in observations], dtype=np.float32)
        spatial[:, 2].fill(0.0)
        dx = np.clip(np.rint(xy_arr[:, 0] - target_arr[:, 0]).astype(np.int64), -obs_radius, obs_radius)
        dy = np.clip(np.rint(xy_arr[:, 1] - target_arr[:, 1]).astype(np.int64), -obs_radius, obs_radius)
        spatial[np.arange(num_agents), 2, obs_radius - dx, obs_radius - dy] = 1.0

        if self.rnn_states is None or len(self.rnn_states) != num_agents:
            self.rnn_states = torch.zeros(
                [num_agents, get_rnn_size(self.cfg)], dtype=torch.float32, device=self.device
            )
        if self.aco.tau is None:
            raise RuntimeError(
                "Trace state is not initialised. Call set_env() after env.reset() and before act()."
            )
        tau_arr = self.aco.observe_batch_for_inference(
            positions=self._global_positions(), radius=TRACE_RADIUS
        )
        with torch.inference_mode():
            obs_torch = {
                "obs": torch.from_numpy(spatial).to(self.device),
                "xy": torch.from_numpy(xy_arr).to(self.device),
                "target_xy": torch.from_numpy(target_arr).to(self.device),
                "tau": torch.from_numpy(tau_arr).to(self.device),
            }
            if getattr(self.ppo, "obs_normalizer", None) is not None:
                obs_torch = prepare_and_normalize_obs(self.ppo, TensorDict(obs_torch))
            if hasattr(self.ppo, "act_logits"):
                action_logits, self.rnn_states = self.ppo.act_logits(obs_torch, self.rnn_states)
            else:
                policy_outputs = self.ppo(
                    obs_torch if isinstance(obs_torch, TensorDict) else TensorDict(obs_torch),
                    self.rnn_states,
                )
                self.rnn_states = policy_outputs["new_rnn_states"]
                action_logits = policy_outputs["action_logits"]
        logits = action_logits.float().cpu().numpy()
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        cdf = np.cumsum(probs, axis=1)
        cdf[:, -1] = 1.0
        u = self._numpy_rng.random(num_agents)
        return (cdf < u[:, None]).sum(axis=1)

    def after_step(self, dones) -> None:
        if all(dones):
            self._clear_memory()


__all__ = ["ARPEWeights", "ARPE"]
