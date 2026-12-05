from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from agents.common import validate_collision_system

ARPE_BRANCH = 0
AO_BRANCH = 1
NUM_BRANCHES = 2
NUM_PRIMITIVE_ACTIONS = 5
SWITCHER_CROP_SIZE = 11
SWITCHER_SPATIAL_SHAPE = (3, SWITCHER_CROP_SIZE, SWITCHER_CROP_SIZE)
SWITCHER_COORD_DIM = 2
SWITCHER_VECTOR_DIM = 2 * SWITCHER_COORD_DIM + 2 * NUM_PRIMITIVE_ACTIONS
SWITCHER_FIELD_SHAPES = {
    "obs": SWITCHER_SPATIAL_SHAPE,
    "xy": (SWITCHER_COORD_DIM,),
    "target_xy": (SWITCHER_COORD_DIM,),
    "caar_action": (NUM_PRIMITIVE_ACTIONS,),
    "aoreplan_action": (NUM_PRIMITIVE_ACTIONS,),
}


def switcher_observation_space():
    from gymnasium import spaces

    return spaces.Dict(
        {
            key: spaces.Box(
                -1024.0 if key in {"xy", "target_xy"} else 0.0,
                1024.0 if key in {"xy", "target_xy"} else 1.0,
                shape=shape,
                dtype=np.float32,
            )
            for key, shape in SWITCHER_FIELD_SHAPES.items()
        }
    )


def _one_hot(actions: np.ndarray) -> np.ndarray:
    result = np.zeros((len(actions), NUM_PRIMITIVE_ACTIONS), dtype=np.float32)
    result[np.arange(len(actions)), actions] = 1.0
    return result


def build_switcher_state(
    observations: Sequence[Mapping],
    arpe_actions: Sequence[int],
    aoreplan_actions: Sequence[int],
) -> dict[str, np.ndarray]:
    # Combine local maps, coordinates, and both candidate actions for the Switcher.
    count = len(observations)
    arpe = np.asarray(arpe_actions, dtype=np.int64).reshape(-1)
    aoreplan = np.asarray(aoreplan_actions, dtype=np.int64).reshape(-1)
    if arpe.shape != (count,) or aoreplan.shape != (count,):
        raise RuntimeError("Switcher action arrays have inconsistent lengths.")
    if np.any((arpe < 0) | (arpe >= NUM_PRIMITIVE_ACTIONS)):
        raise RuntimeError("ARPE produced an invalid primitive action.")
    if np.any((aoreplan < 0) | (aoreplan >= NUM_PRIMITIVE_ACTIONS)):
        raise RuntimeError("AORePlan produced an invalid primitive action.")

    expected_crop = (SWITCHER_CROP_SIZE, SWITCHER_CROP_SIZE)
    radius = SWITCHER_CROP_SIZE // 2
    obs_list = []
    ag_list = []
    xy_list = []
    tgt_list = []
    for obs in observations:
        obstacles = np.asarray(obs["obstacles"], dtype=np.float32)
        agents = np.asarray(obs["agents"], dtype=np.float32)
        if obstacles.shape != expected_crop or agents.shape != expected_crop:
            raise RuntimeError("Switcher requires aligned 11x11 obstacle and agent crops.")
        obs_list.append(obstacles)
        ag_list.append(agents)
        xy_list.append(obs["xy"])
        tgt_list.append(obs["target_xy"])

    xy_arr = np.asarray(xy_list, dtype=np.float32).reshape(count, 2)
    target_arr = np.asarray(tgt_list, dtype=np.float32).reshape(count, 2)
    spatial = np.empty((count, 3, SWITCHER_CROP_SIZE, SWITCHER_CROP_SIZE), dtype=np.float32)
    if count:
        np.clip(np.asarray(obs_list, dtype=np.float32), 0.0, 1.0, out=spatial[:, 0])
        np.clip(np.asarray(ag_list, dtype=np.float32), 0.0, 1.0, out=spatial[:, 1])
        spatial[:, 2].fill(0.0)
        dx = np.clip(np.rint(xy_arr[:, 0] - target_arr[:, 0]).astype(np.int64), -radius, radius)
        dy = np.clip(np.rint(xy_arr[:, 1] - target_arr[:, 1]).astype(np.int64), -radius, radius)
        spatial[np.arange(count), 2, radius - dx, radius - dy] = 1.0

    return {
        "obs": spatial,
        "xy": xy_arr,
        "target_xy": target_arr,
        "caar_action": _one_hot(arpe),
        "aoreplan_action": _one_hot(aoreplan),
    }


@dataclass(frozen=True)
class PreparedSwitcherStep:
    arpe_actions: tuple[int, ...]
    aoreplan_actions: tuple[int, ...]
    switch_allowed_mask: tuple[bool, ...]
    switcher_state: Mapping[str, np.ndarray]


class SwitcherController:
    def __init__(self, arpe, aoreplan):
        self.arpe = arpe
        self.aoreplan = aoreplan
        self._pending: PreparedSwitcherStep | None = None
        self.after_reset()

    def set_grid_config(self, grid_config) -> None:
        validate_collision_system(grid_config, "HSRR")
        self.arpe.set_grid_config(grid_config)

    def set_env(self, env) -> None:
        self.arpe.set_env(env)

    def after_reset(self) -> None:
        self.arpe.after_reset()
        self.aoreplan.reset()
        self._pending = None
        self._agent_count: int | None = None

    @staticmethod
    def _primitive_actions(actions, count: int, source: str) -> tuple[int, ...]:
        values = np.asarray(actions, dtype=object).reshape(-1)
        if values.shape != (count,):
            raise RuntimeError(f"{source} returned the wrong number of actions.")
        converted = []
        for action in values:
            try:
                integer = int(action)
            except (TypeError, ValueError, OverflowError) as exc:
                raise RuntimeError(f"{source} returned invalid action {action!r}.") from exc
            if integer != action or not 0 <= integer < NUM_PRIMITIVE_ACTIONS:
                raise RuntimeError(f"{source} returned invalid action {action!r}.")
            converted.append(integer)
        return tuple(converted)

    def prepare_actions(self, observations, rewards=None, dones=None, infos=None):
        if self._pending is not None:
            raise RuntimeError("The previous switch decision was not applied.")
        raw_observations = tuple(observations)
        count = len(raw_observations)
        if count < 1:
            raise RuntimeError("Switcher received an empty agent batch.")
        arpe_actions = self._primitive_actions(
            self.arpe.act(raw_observations, rewards, dones, infos), count, "ARPE"
        )
        step = self.aoreplan.propose(raw_observations)
        try:
            if len(step.planned_mask) != count or not all(step.planned_mask):
                raise RuntimeError("AORePlan must provide one primitive action per agent.")
            aoreplan_actions = self._primitive_actions(step.actions, count, "AORePlan")
            switcher_state = build_switcher_state(raw_observations, arpe_actions, aoreplan_actions)
        except Exception:
            self.aoreplan.commit([False] * count)
            raise
        self._pending = PreparedSwitcherStep(
            arpe_actions=arpe_actions,
            aoreplan_actions=aoreplan_actions,
            # A planner wait is handled by ARPE without a Switcher decision.
            switch_allowed_mask=tuple(action != 0 for action in aoreplan_actions),
            switcher_state=switcher_state,
        )
        return self._pending

    def resolve_actions(self, branches: Sequence[int]) -> tuple[int, ...]:
        pending = self._pending
        if pending is None:
            raise RuntimeError("prepare_actions() must be called before resolve_actions().")
        count = len(pending.arpe_actions)
        switch_allowed = np.asarray(pending.switch_allowed_mask, dtype=bool)
        requested = np.asarray(branches, dtype=np.int64).reshape(-1)
        if requested.shape != (int(switch_allowed.sum()),) or np.any(
            (requested < 0) | (requested >= NUM_BRANCHES)
        ):
            raise ValueError("Switcher choices must match the number of non-wait AORePlan actions.")

        executed_ao = np.zeros(count, dtype=bool)
        executed_ao[switch_allowed] = requested == AO_BRANCH
        final_actions = tuple(
            ao if use_ao else arpe
            for arpe, ao, use_ao in zip(pending.arpe_actions, pending.aoreplan_actions, executed_ao)
        )
        # Match actual actions, even when both branches proposed the same move.
        commit = [actual == ao for actual, ao in zip(final_actions, pending.aoreplan_actions)]
        try:
            self.aoreplan.commit(commit)
        except Exception:
            self._pending = None
            raise

        if self._agent_count is None:
            self._agent_count = count
        elif self._agent_count != count:
            raise RuntimeError("Agent count changed without an environment reset.")
        self._pending = None
        return final_actions

    def after_step(self, dones: Sequence[bool]) -> None:
        flags = tuple(bool(value) for value in dones)
        self.arpe.after_step(flags)
        if self._agent_count is not None and len(flags) != self._agent_count:
            raise RuntimeError("Done mask and agent count differ.")


__all__ = [
    "AO_BRANCH",
    "ARPE_BRANCH",
    "NUM_BRANCHES",
    "NUM_PRIMITIVE_ACTIONS",
    "SWITCHER_COORD_DIM",
    "SWITCHER_CROP_SIZE",
    "SWITCHER_FIELD_SHAPES",
    "SWITCHER_SPATIAL_SHAPE",
    "SWITCHER_VECTOR_DIM",
    "PreparedSwitcherStep",
    "SwitcherController",
    "build_switcher_state",
    "switcher_observation_space",
]
