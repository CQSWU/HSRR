from collections.abc import MutableMapping
from copy import deepcopy
from pathlib import Path
import re

import gymnasium as gym
from gymnasium import ObservationWrapper
from gymnasium.spaces import Box
import numpy as np
from pogema import GridConfig
import yaml

from learning.grid_memory import MultipleGridMemory
from pomapf_env.trace import SharedTrace, find_grid, global_positions


class _LazyMapsRegistry(MutableMapping):
    """Load bundled map YAML files only on first access."""

    def __init__(self, maps_dir: Path):
        self._maps_dir = maps_dir
        self._data: dict[str, str] | None = None

    def _ensure_loaded(self) -> dict[str, str]:
        if self._data is None:
            loaded: dict[str, str] = {}
            for filename in ("train.yaml", "test.yaml"):
                path = self._maps_dir / filename
                if path.exists():
                    loaded.update(yaml.safe_load(path.read_text(encoding="utf-8")))
            self._data = loaded
        return self._data

    def __getitem__(self, key):
        return self._ensure_loaded()[key]

    def __setitem__(self, key, value):
        self._ensure_loaded()[key] = value

    def __delitem__(self, key):
        del self._ensure_loaded()[key]

    def __iter__(self):
        return iter(self._ensure_loaded())

    def __len__(self):
        return len(self._ensure_loaded())


MAPS_REGISTRY = _LazyMapsRegistry(Path(__file__).parent.parent / "maps")


def get_square_target(x, y, tx, ty, obs_radius):
    full_size = obs_radius * 2 + 1
    result = np.zeros((full_size, full_size), dtype=np.float32)
    dx = max(-obs_radius, min(obs_radius, int(round(float(x) - float(tx)))))
    dy = max(-obs_radius, min(obs_radius, int(round(float(y) - float(ty)))))
    result[obs_radius - dx, obs_radius - dy] = 1.0
    return result


class FailedMoveCredit(gym.Wrapper):
    extra_failed_nonstay_penalty = 0.0098

    def __init__(self, env):
        super().__init__(env)
        self.num_agents = env.num_agents
        self.is_multiagent = True

    def step(self, actions):
        grid = find_grid(self.env)
        before = np.asarray(grid.positions_xy, dtype=np.int64).copy()
        observations, rewards, terminated, truncated, infos = self.env.step(actions)
        next_grid = find_grid(self.env)
        if next_grid is grid:
            after = np.asarray(next_grid.positions_xy, dtype=np.int64)
            failed = (np.asarray(actions, dtype=np.int64) != 0) & np.all(
                after == before, axis=1
            )
            rewards = (
                np.asarray(rewards, dtype=np.float32)
                - failed.astype(np.float32) * self.extra_failed_nonstay_penalty
            ).tolist()
        return observations, rewards, terminated, truncated, infos


class RewardShaping(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self._previous_xy = None

    def step(self, action):
        observations, rewards, terminated, truncated, infos = self.env.step(action)
        for i in range(self.env.unwrapped.grid_config.num_agents):
            reward = rewards[i] - 0.0001
            if action[i] != 0 and tuple(self._previous_xy[i]) == tuple(observations[i]["xy"]):
                reward -= 0.0002
            rewards[i] = reward
            self._previous_xy[i] = observations[i]["xy"]
        return observations, rewards, terminated, truncated, infos

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._previous_xy = [np.asarray(obs["xy"]).copy() for obs in observation]
        return observation, info


class EnvAttributesWrapper(gym.Wrapper):
    @property
    def grid_config(self):
        return self.env.unwrapped.grid_config

    @property
    def num_agents(self):
        return self.grid_config.num_agents

    def get_num_agents(self):
        return self.num_agents

    @property
    def is_multiagent(self):
        return True

    @property
    def grid(self):
        return self._find_attr_in_chain("grid")

    def _find_attr_in_chain(self, name):
        current = self.env
        while hasattr(current, "env"):
            if hasattr(current, name):
                return getattr(current, name)
            current = current.env
        return getattr(current, name)

    def __getattr__(self, name):
        if name in ("env", "_env", "_previous_xy", "_configs", "_rnd"):
            raise AttributeError(name)
        return self._find_attr_in_chain(name)


class MultiMapWrapper(gym.Wrapper):
    @property
    def grid_config(self):
        return self.env.unwrapped.grid_config

    def __init__(self, env):
        super().__init__(env)
        self._configs = []
        self._rnd = np.random.default_rng(self.grid_config.seed)
        pattern = self.grid_config.map_name
        if not pattern:
            return

        map_path = Path(pattern)
        if map_path.exists() and map_path.suffix.lower() in (".yaml", ".yml"):
            file_maps = yaml.safe_load(map_path.read_text(encoding="utf-8"))
            if not isinstance(file_maps, dict) or not file_maps:
                raise ValueError(f"Map file must contain a non-empty YAML mapping: {map_path}")
            candidates = file_maps.items()
        elif pattern in MAPS_REGISTRY:
            candidates = ((pattern, MAPS_REGISTRY[pattern]),)
        else:
            try:
                matcher = re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"Invalid map-name regular expression {pattern!r}: {exc}") from exc
            candidates = (
                (name, value) for name, value in MAPS_REGISTRY.items() if matcher.match(name)
            )

        for map_name, map_value in candidates:
            cfg = deepcopy(self.grid_config)
            cfg.map = map_value
            cfg.map_name = map_name
            self._configs.append(GridConfig(**cfg.dict()))
        if not self._configs:
            raise KeyError(f"No map matching: {pattern}")

    def step(self, action):
        observations, rewards, terminated, truncated, info = self.env.step(action)
        cfg = self.grid_config
        if cfg.map_name:
            prefix = cfg.map_name.split("-")[0]
            for i in range(cfg.num_agents):
                extra = info[i].get("episode_extra_stats")
                if extra:
                    for key, value in list(extra.items()):
                        if key != "Done":
                            extra[f"{key}-{prefix}"] = value
        return observations, rewards, terminated, truncated, info

    def reset(self, **kwargs):
        if self._configs:
            cfg = deepcopy(self._configs[self._rnd.integers(0, len(self._configs))])
            self.env.unwrapped.grid_config = cfg
        return self.env.reset(**kwargs)


class MatrixObservationWrapper(ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        full_size = self.env.observation_space["obstacles"].shape[0]
        self.observation_space = gym.spaces.Dict(
            obs=Box(0.0, 1.0, shape=(3, full_size, full_size)),
            xy=Box(-1024, 1024, shape=(2,), dtype=np.float32),
            target_xy=Box(-1024, 1024, shape=(2,), dtype=np.float32),
        )
        self.num_agents = self.env.num_agents
        self.is_multiagent = self.env.is_multiagent

    @staticmethod
    def to_matrix(observations):
        obs_radius = observations[0]["obstacles"].shape[0] // 2
        return [
            {
                "obs": np.concatenate(
                    [
                        obs["obstacles"][None],
                        obs["agents"][None],
                        get_square_target(*obs["xy"], *obs["target_xy"], obs_radius)[None],
                    ]
                ).astype(np.float32),
                "xy": np.array(obs["xy"], dtype=np.float32),
                "target_xy": np.array(obs["target_xy"], dtype=np.float32),
            }
            for obs in observations
        ]

    def observation(self, observation):
        return self.to_matrix(observation)


class GridMemoryObservationWrapper(gym.Wrapper):
    def __init__(self, env, memory_radius=7):
        super().__init__(env)
        self.memory_radius = int(memory_radius)
        if self.memory_radius < 1:
            raise ValueError("Grid-memory radius must be at least 1.")
        self.grid_memory = MultipleGridMemory()
        size = self.memory_radius * 2 + 1
        spaces = dict(self.env.observation_space.spaces)
        for key in ("obstacles", "agents"):
            spaces[key] = Box(0, 1, shape=(size, size), dtype=spaces[key].dtype)
        self.observation_space = gym.spaces.Dict(spaces)
        self.num_agents = self.env.num_agents
        self.is_multiagent = self.env.is_multiagent

    def _augment(self, observations):
        observations = deepcopy(observations)
        self.grid_memory.update(observations)
        self.grid_memory.modify_observation(observations, self.memory_radius)
        return observations

    def reset(self, **kwargs):
        observations, info = self.env.reset(**kwargs)
        self.grid_memory.clear()
        return self._augment(observations), info

    def step(self, actions):
        observations, rewards, terminated, truncated, infos = self.env.step(actions)
        done = np.logical_or(np.asarray(terminated, dtype=bool), np.asarray(truncated, dtype=bool))
        if done.size and np.all(done):
            self.grid_memory.clear()
        return self._augment(observations), rewards, terminated, truncated, infos


class TauObservationWrapper(gym.Wrapper):
    def __init__(self, env, rho=0.1, tau_radius=None, include_free_mask=False):
        super().__init__(env)
        self.include_free_mask = bool(include_free_mask)
        channels, height, width = self.env.observation_space["obs"].shape
        if channels != 3 or height != width or height % 2 != 1:
            raise ValueError("TauObservationWrapper requires a 3xHxH odd square obs.")
        self.aco = SharedTrace(rho=rho)
        self._trace_grid = None
        self.tau_radius = height // 2 if tau_radius is None else int(tau_radius)
        if self.tau_radius < 1:
            raise ValueError("tau_radius must be at least 1.")
        tau_size = 2 * self.tau_radius + 1
        bound = 1.0 / self.aco.rho
        spaces = dict(self.env.observation_space.spaces)
        spaces["tau"] = Box(-bound, bound, shape=(1, tau_size, tau_size), dtype=np.float32)
        if self.include_free_mask:
            spaces["tau_free_mask"] = Box(0.0, 1.0, shape=(1, tau_size, tau_size), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(spaces)
        self.num_agents = self.env.num_agents
        self.is_multiagent = self.env.is_multiagent

    def _grid(self):
        return find_grid(self.env)

    def _global_positions(self):
        return global_positions(self._grid())

    def _configure_trace(self, clear):
        grid = self._grid()
        self.aco.configure_from_obstacle_mask(np.asarray(grid.obstacles, dtype=bool), clear=clear)
        self._trace_grid = grid

    def _observe(self, observations, reset):
        positions = self._global_positions()
        if reset:
            self.aco.tau.fill(0.0)
            self.aco._update_trace(positions, evaporate=False)
            self.aco.prev_positions = positions
        else:
            self.aco._update_trace(positions)
            self.aco.prev_positions = positions
        self.aco.add_tau_observation(
            observations,
            positions=positions,
            radius=self.tau_radius,
            include_free_mask=self.include_free_mask,
        )

    def reset(self, **kwargs):
        observations, info = self.env.reset(**kwargs)
        self._configure_trace(clear=True)
        self._observe(observations, reset=True)
        return observations, info

    def step(self, action):
        observations, rewards, terminated, truncated, infos = self.env.step(action)
        reset = self._grid() is not self._trace_grid
        if reset:
            self._configure_trace(clear=True)
        self._observe(observations, reset=reset)
        return observations, rewards, terminated, truncated, infos
