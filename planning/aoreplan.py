from __future__ import annotations

from dataclasses import dataclass
import shutil
import sys
from typing import Sequence

import numpy as np
from pogema import GridConfig

# Use Python on Windows and the C++ planner elsewhere.
if sys.platform == "win32":
    from planning.planner_python import planner
else:
    import cppimport.import_hook

    if shutil.which("g++") is None:
        cppimport.settings["release_mode"] = True
    from planning.planner import planner

INF = 1_000_000_000
FAILURE_CACHE_PROBABILITY = 0.5
_FAILURE_CACHE_SEED_SALT = 0xFA11CA

_MOVES = tuple(tuple(move) for move in GridConfig().MOVES)
_ACTION_BY_DELTA = {move: index for index, move in enumerate(_MOVES)}


_EMPTY_GRID = np.empty((0, 0), dtype=np.uint8)


def _update_map(local_planner, observation, other_agents):
    obstacles = np.asarray(observation["obstacles"])
    origin_x = int(observation["xy"][0]) - obstacles.shape[0] // 2
    origin_y = int(observation["xy"][1]) - obstacles.shape[1] // 2
    if hasattr(local_planner, "update_obstacles_grid"):
        agents_grid = _EMPTY_GRID if other_agents is None else np.asarray(other_agents)
        local_planner.update_obstacles_grid(obstacles, agents_grid, origin_x, origin_y)
    else:
        other_coords = [] if other_agents is None else np.argwhere(other_agents)
        local_planner.update_obstacles(np.argwhere(obstacles), other_coords, (origin_x, origin_y))


def _path_action(path):
    if path is None or path[1][0] >= INF:
        return None
    (sx, sy), (dx, dy) = path
    return _ACTION_BY_DELTA[(dx - sx, dy - sy)]


class AORePlanBase:
    def __init__(self, max_steps: int = INF, seed=None):
        self.planner = None
        self.max_steps = int(max_steps)
        self.rnd = np.random.default_rng(seed)
        cache_seed = (
            None if seed is None else np.random.SeedSequence([int(seed), _FAILURE_CACHE_SEED_SALT])
        )
        self.failure_cache_rnd = np.random.default_rng(cache_seed)

    def act(self, observations):
        count = len(observations)
        if self.planner is None:
            self.planner = [planner(self.max_steps) for _ in range(count)]
        elif len(self.planner) != count:
            raise ValueError("Reset AORePlan before changing the agent count.")

        actions = []
        for local_planner, obs in zip(self.planner, observations):
            position = tuple(map(int, obs["xy"]))
            target = tuple(map(int, obs["target_xy"]))
            _update_map(local_planner, obs, obs["agents"])

            cache_failed = True
            if local_planner.proposal_failed(position):
                # Cache failed moves with probability 0.5 to break repeated conflicts.
                cache_failed = self.failure_cache_rnd.random() < FAILURE_CACHE_PROBABILITY
            local_planner.observe_position(position, cache_failed)

            if position == target:
                actions.append(None)
                continue

            local_planner.plan_path(position, target)
            action = _path_action(local_planner.get_next_node(True))
            if action is None:
                local_planner.release_failed_actions()
            actions.append(action)
        return actions

    def commit_proposals(self, executed_mask):
        if self.planner is None:
            raise RuntimeError("AORePlan must act before proposals can be committed.")
        if len(executed_mask) != len(self.planner):
            raise ValueError("executed_mask and AORePlan planners must have equal sizes.")
        for local_planner, executed in zip(self.planner, executed_mask):
            if not executed:
                local_planner.cancel_desired()


def _local_cell_is_free(observation, action):
    if action in (None, 0):
        return False
    try:
        obstacles = np.asarray(observation["obstacles"])
        agents = np.asarray(observation["agents"])
        di, dj = _MOVES[int(action)]
        i, j = obstacles.shape[0] // 2 + di, obstacles.shape[1] // 2 + dj
        return bool(
            0 <= i < obstacles.shape[0]
            and 0 <= j < obstacles.shape[1]
            and obstacles[i, j] == 0
            and agents[i, j] == 0
        )
    except (IndexError, KeyError, TypeError, ValueError):
        return False


def original_random_or_stay(observation, rnd):
    if rnd.random() <= 0.5:
        return 0
    actions = [1, 2, 3, 4]
    rnd.shuffle(actions)
    obstacles = np.asarray(observation["obstacles"])
    i, j = obstacles.shape[0] // 2, obstacles.shape[1] // 2
    for action in actions:
        di, dj = _MOVES[action]
        if obstacles[i + di, j + dj] == 0:
            return action
    return 0


class StaticAStarCheck:
    def __init__(self, max_steps: int = INF):
        self.max_steps = int(max_steps)
        self._planners = None

    def observe(self, observations):
        count = len(observations)
        if self._planners is None:
            self._planners = [planner(self.max_steps) for _ in range(count)]
        elif len(self._planners) != count:
            raise ValueError("Static A* agent count changed without reset.")
        for local_planner, obs in zip(self._planners, observations):
            _update_map(local_planner, obs, None)

    def get_action(self, index, observation):
        if self._planners is None:
            raise RuntimeError("Observe the agent batch before querying static A*.")
        local_planner = self._planners[index]
        local_planner.update_static_path(
            tuple(map(int, observation["xy"])),
            tuple(map(int, observation["target_xy"])),
        )
        action = _path_action(local_planner.get_next_node(False))
        local_planner.cancel_desired()
        return action


class AORePlanWrapper:
    def __init__(self, agent, max_steps: int = INF):
        self.agent = agent
        self.rnd = agent.rnd
        self.static_astar = StaticAStarCheck(max_steps=max_steps)
        self.previous_position = None
        self.last_target = None
        self.last_dynamic_override_mask = None

    def _ensure_state(self, count):
        if self.previous_position is None:
            self.previous_position = [None] * count
            self.last_target = [None] * count
        elif len(self.previous_position) != count:
            raise ValueError("AORePlan agent count changed without reset.")

    def _static_astar_action(self, index, observation):
        action = self.static_astar.get_action(index, observation)
        return int(action) if _local_cell_is_free(observation, action) else 0

    @staticmethod
    def _returns_to_previous_position(position, action, previous):
        if action in (None, 0) or previous is None:
            return False
        dx, dy = _MOVES[int(action)]
        return (position[0] + dx, position[1] + dy) == previous

    def commit_proposals(self, executed_mask):
        self.agent.commit_proposals(
            [
                bool(executed) and not overridden
                for executed, overridden in zip(executed_mask, self.last_dynamic_override_mask)
            ]
        )

    def act(self, observations):
        actions = list(self.agent.act(observations))
        self._ensure_state(len(actions))
        self.static_astar.observe(observations)
        self.last_dynamic_override_mask = [False] * len(actions)

        for index, obs in enumerate(observations):
            raw_action = actions[index]
            position = tuple(map(int, obs["xy"]))
            target = tuple(map(int, obs["target_xy"]))
            if self.last_target[index] != target:
                self.previous_position[index] = None
                self.last_target[index] = target

            previous = self.previous_position[index]
            # Record every timestep, including waits and blocked moves.
            self.previous_position[index] = position

            if position == target:
                actions[index] = 0
                continue
            if raw_action is None:
                actions[index] = original_random_or_stay(obs, self.rnd)
                self.last_dynamic_override_mask[index] = True
                continue
            if not self._returns_to_previous_position(position, raw_action, previous):
                continue

            static_action = self._static_astar_action(index, obs)
            # Replace the reverse proposal only if the static action is not reverse.
            if not self._returns_to_previous_position(position, static_action, previous):
                actions[index] = int(static_action)
                self.last_dynamic_override_mask[index] = True
        return actions


@dataclass(frozen=True)
class AORePlanStep:
    actions: tuple[int | None, ...]
    planned_mask: tuple[bool, ...]


class AORePlanBranch:
    def __init__(self, *, max_steps: int = INF, seed: int | None = None):
        self.max_steps = int(max_steps)
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        base = AORePlanBase(max_steps=self.max_steps, seed=self.seed)
        self._wrapper = AORePlanWrapper(base, max_steps=self.max_steps)
        self._pending: AORePlanStep | None = None

    def propose(self, observations: Sequence) -> AORePlanStep:
        if self._pending is not None:
            raise RuntimeError("The previous AORePlan batch must be committed before propose().")
        actions = self._wrapper.act(observations)
        if len(actions) != len(observations):
            raise RuntimeError("AORePlan returned an inconsistent candidate batch.")
        self._pending = AORePlanStep(
            actions=tuple(actions),
            planned_mask=tuple(action is not None for action in actions),
        )
        return self._pending

    def commit(self, executed_mask: Sequence[bool]) -> None:
        if self._pending is None:
            raise RuntimeError("propose() must be called before commit().")
        if len(executed_mask) != len(self._pending.actions):
            raise ValueError("executed_mask and the pending AORePlan batch must have equal sizes.")
        if any(matched and not planned for matched, planned in zip(executed_mask, self._pending.planned_mask)):
            raise ValueError("A missing AORePlan proposal cannot be committed.")
        self._wrapper.commit_proposals(executed_mask)
        self._pending = None
