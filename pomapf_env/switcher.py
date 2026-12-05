from __future__ import annotations

from copy import deepcopy

import gymnasium as gym
import numpy as np

from agents.arpe import ARPE, ARPEWeights
from agents.common import validate_collision_system
from agents.controller import SwitcherController, switcher_observation_space
from planning.aoreplan import AORePlanBranch
from pomapf_env.env import make_pomapf


class SwitcherEnv(gym.Env):
    metadata = {"render_modes": []}
    controller_class = SwitcherController

    def __init__(
        self,
        *,
        grid_config,
        candidate_artifact: ARPEWeights,
        candidate_device: str = "cuda",
        max_planning_steps: int = 10_000,
        candidate_factory=ARPE,
        planner_factory=AORePlanBranch,
        base_env_factory=make_pomapf,
    ):
        super().__init__()
        validate_collision_system(grid_config, "Switcher training")
        self.base_env = base_env_factory(grid_config=deepcopy(grid_config))
        seed = int(grid_config.seed or 0)
        candidate = candidate_factory(candidate_artifact, seed=seed, device=str(candidate_device))
        planner = planner_factory(max_steps=int(max_planning_steps), seed=seed)
        self.controller = self.controller_class(candidate, planner)
        self.candidate = candidate
        self.candidate_artifact = candidate_artifact
        self.observation_space = switcher_observation_space()
        self.action_space = gym.spaces.Discrete(2)
        self.num_agents = int(grid_config.num_agents)
        self.is_multiagent = True
        self._prepared = None

    @property
    def grid_config(self):
        return self.base_env.grid_config

    @property
    def grid(self):
        return self.base_env.grid

    def get_num_agents(self):
        return self.num_agents

    @staticmethod
    def _feature_observations(features):
        count = int(np.asarray(features["obs"]).shape[0])
        return [
            {key: np.asarray(value[i], dtype=np.float32).copy() for key, value in features.items()}
            for i in range(count)
        ]

    def _start_policy_episode(self, observations, infos):
        self.controller.after_reset()
        self.controller.set_grid_config(self.base_env.grid_config)
        self.controller.set_env(self.base_env)
        count = len(observations)
        self._prepared = self.controller.prepare_actions(
            observations, np.zeros(count, dtype=np.float32), np.zeros(count, dtype=np.bool_), infos
        )
        return self._feature_observations(self._prepared.switcher_state)

    def reset(self, *, seed=None, options=None):
        del options
        if seed is not None:
            self.base_env.grid_config.seed = int(seed)
        observations, infos = self.base_env.reset()
        return self._start_policy_episode(observations, infos), infos

    def step(self, selector_actions):
        if self._prepared is None:
            raise RuntimeError("reset() must be called before step().")
        choices = np.asarray(selector_actions, dtype=np.int64).reshape(-1)
        if choices.shape != (self.num_agents,):
            raise ValueError("Switcher returned the wrong number of training actions.")
        switch_allowed = np.asarray(self._prepared.switch_allowed_mask, dtype=bool)
        actions = self.controller.resolve_actions(choices[switch_allowed])
        observations, rewards, terminated, truncated, infos = self.base_env.step(list(actions))
        done = np.logical_or(np.asarray(terminated, dtype=np.bool_), np.asarray(truncated, dtype=np.bool_))
        self.controller.after_step(done)

        rewards_array = np.asarray(rewards, dtype=np.float32)
        if bool(done.size and np.all(done)):
            next_features = self._start_policy_episode(observations, infos)
        else:
            self._prepared = self.controller.prepare_actions(observations, rewards_array, done, infos)
            next_features = self._feature_observations(self._prepared.switcher_state)

        return next_features, rewards_array.tolist(), list(terminated), list(truncated), infos

    def close(self):
        self._prepared = None
        return self.base_env.close()


__all__ = ["SwitcherEnv", "switcher_observation_space"]
