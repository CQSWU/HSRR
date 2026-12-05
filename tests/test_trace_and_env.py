from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import yaml

import train_arpe
from agents.controller import build_switcher_state
from pomapf_env.env import POMAPFConfig, make_pomapf
from pomapf_env.trace import SharedTrace
from pomapf_env.wrappers import (
    FailedMoveCredit,
    MAPS_REGISTRY,
    MatrixObservationWrapper,
    TauObservationWrapper,
    get_square_target,
)

ROOT = Path(__file__).resolve().parents[1]


# --- SharedTrace core math ---


def test_shared_trace_decay_occupancy_and_local_pressure():
    state = SharedTrace(rho=0.1)
    obstacles = np.zeros((5, 5), dtype=bool)
    obstacles[0, 0] = True
    state.configure_from_obstacle_mask(obstacles, clear=True)

    # Decaying continuous occupancy converges to (1 - 0.9^100) / 0.1.
    for step in range(1, 101):
        state._update_trace([(2, 2)], evaporate=step > 1)
    assert float(state.tau[2, 2]) == pytest.approx((1.0 - 0.9**100) / 0.1, abs=1e-5)

    # Single-step evaporation and duplicate-position deduplication.
    state.tau.fill(0.0)
    state.tau[2, 2] = 2.0
    state._update_trace([], evaporate=True)
    assert float(state.tau[2, 2]) == pytest.approx(1.8)
    state.tau.fill(0.0)
    state._update_trace([(2, 2), (2, 2)], evaporate=False)
    assert float(state.tau[2, 2]) == pytest.approx(1.0)

    # Reset clears previous trace and supports both matrix/raw obs and explicit radius.
    state.tau[1, 1] = 7.0
    obs = [{"obs": np.zeros((3, 11, 11), dtype=np.float32), "xy": np.array([2, 2], dtype=np.float32)}]
    state.reset_episode(obs, positions=[(2, 2)], radius=1)
    assert float(state.tau[1, 1]) == 0.0 and float(state.tau[2, 2]) == 1.0
    assert obs[0]["tau"].shape == (1, 3, 3) and float(obs[0]["tau"][0, 1, 1]) > 0.0

    raw_obs = [{"obstacles": np.zeros((3, 3), dtype=np.float32), "xy": np.array([2, 2], dtype=np.float32)}]
    state.reset_episode(raw_obs, positions=[(2, 2)])
    assert raw_obs[0]["tau"].shape == (1, 3, 3) and float(raw_obs[0]["tau"][0, 1, 1]) > 0.0

    # Local pressure is mean-centered over free cells, zero on obstacles/uniform, excludes edge padding.
    state.tau.fill(0.0)
    np.testing.assert_array_equal(state.extract_local_tau(2, 2, 1), np.zeros((3, 3), dtype=np.float32))
    state.tau.fill(3.0)
    np.testing.assert_allclose(state.extract_local_tau(2, 2, 1), np.zeros((3, 3), dtype=np.float32), atol=1e-7)

    state.tau.fill(0.0)
    state.tau[2, 2], state.tau[1, 2], state.tau[0, 0] = 4.0, 1.0, 0.9
    local = state.extract_local_tau(1, 1, radius=1)
    mean = 5.0 / 8.0
    assert float(local[1, 2]) == pytest.approx(1.0 - mean)
    assert float(local[2, 2]) == pytest.approx(4.0 - mean)
    assert float(local[0, 0]) == 0.0

    state.tau.fill(0.0)
    state.tau[0, 1], state.tau[1, 0] = 2.0, 4.0
    edge = state.extract_local_tau(0, 0, radius=1)
    assert float(edge[0, 0]) == 0.0 and float(edge[1, 1]) == 0.0
    assert float(edge[1, 2]) == pytest.approx(0.0)
    assert float(edge[2, 1]) == pytest.approx(2.0)
    assert float(edge[2, 2]) == pytest.approx(-2.0)


# --- Auto-reset trace wrapper lifecycle ---


def _map(size=16, obstacle=None):
    cells = [["."] * size for _ in range(size)]
    if obstacle is not None:
        cells[obstacle[0]][obstacle[1]] = "#"
    return "\n".join("".join(row) for row in cells)


def _grid(**changes):
    values = dict(
        map=_map(),
        map_name=None,
        width=16,
        height=16,
        num_agents=2,
        agents_xy=[[4, 4], [8, 8]],
        targets_xy=[[[10, 10], [3, 4]], [[3, 3], [8, 9]]],
        seed=1,
        obs_radius=5,
        max_episode_steps=3,
        on_target="restart",
        collision_system="block_both",
    )
    values.update(changes)
    return POMAPFConfig(**values)


@pytest.fixture
def trace_env_factory(monkeypatch):
    created = []

    def factory(grid=None, *, auto_reset=True):
        grid = _grid() if grid is None else grid
        monkeypatch.setattr(
            train_arpe, "make_pomapf", lambda *, grid_config: make_pomapf(grid_config=grid_config, auto_reset=auto_reset)
        )
        cfg = SimpleNamespace(
            encoder_custom="epom_trace_context",
            seed=1,
            full_config={
                "environment": {
                    "grid_config": grid.dict(),
                    "grid_memory_obs_radius": 7,
                    "tau_rho": 0.1,
                    "tau_radius": 5,
                }
            },
        )
        env = train_arpe.create_pogema_env("POMAPF-EPOM-ST-v0", cfg)
        created.append(env)
        cur = env
        while not isinstance(cur, TauObservationWrapper):
            cur = cur.env
        return env, cur

    yield factory
    for env in created:
        env.close()


def _assert_first_frame(trace, observations):
    grid = trace._grid()
    obstacles = np.asarray(grid.obstacles, dtype=bool)
    positions = trace._global_positions()
    expected = np.zeros(obstacles.shape, dtype=np.float32)
    for xy in {tuple(p) for p in positions}:
        expected[xy] = 1.0
    np.testing.assert_array_equal(trace.aco.tau, expected)
    np.testing.assert_array_equal(trace.aco._obstacle_mask, obstacles)
    ref = SharedTrace(rho=0.1)
    ref.configure_from_obstacle_mask(obstacles, clear=True)
    ref.tau[:] = expected
    for obs, (r, c) in zip(observations, positions):
        np.testing.assert_array_equal(obs["tau"][0], ref.extract_local_tau(r, c, 5))
        np.testing.assert_array_equal(obs["tau_free_mask"][0], ref.extract_local_free_mask(r, c, 5).astype(np.float32))
        assert obs["bonus_tie_ranks"].shape == (2, 5)
        assert set(obs) == {"obs", "xy", "target_xy", "tau", "tau_free_mask", "bonus_tie_ranks"}


@pytest.mark.parametrize("collision_system", ["block_both", "soft"])
def test_same_map_autoreset_starts_fresh(trace_env_factory, collision_system):
    env, trace = trace_env_factory(_grid(collision_system=collision_system))
    obs, _ = env.reset()
    _assert_first_frame(trace, obs)
    prev_grid = trace._grid()
    for step in range(1, 7):
        obs, _, terminated, truncated, _ = env.step([0, 0])
        if step % 3 == 0:
            assert all(truncated) and not any(terminated) and trace._grid() is not prev_grid
            _assert_first_frame(trace, obs)
            prev_grid = trace._grid()
        else:
            assert trace._grid() is prev_grid


@pytest.mark.parametrize("second_size", [16, 20])
def test_autoreset_rebinds_changed_map_mask_and_shape(trace_env_factory, monkeypatch, second_size):
    monkeypatch.setitem(MAPS_REGISTRY, "trace-auto-map-0", _map(16, (5, 5)))
    monkeypatch.setitem(MAPS_REGISTRY, "trace-auto-map-1", _map(second_size, (6, 6)))
    env, trace = trace_env_factory(_grid(map=None, map_name="trace-auto-map-"))
    obs, _ = env.reset()
    _assert_first_frame(trace, obs)
    old_grid = trace._grid()
    for _ in range(3):
        obs, _, _, truncated, _ = env.step([0, 0])
    assert all(truncated) and trace._grid() is not old_grid
    assert trace._grid().config.map_name == "trace-auto-map-1"
    _assert_first_frame(trace, obs)


def test_non_autoreset_lifelong_partial_and_full_termination_trace_rules(trace_env_factory):
    # Without autoreset, final trace accumulates until explicit reset.
    env, trace = trace_env_factory(auto_reset=False)
    env.reset()
    for _ in range(3):
        _, _, _, truncated, _ = env.step([0, 0])
    assert all(truncated) and float(trace.aco.tau.max()) == pytest.approx(3.439)
    obs, _ = env.reset()
    _assert_first_frame(trace, obs)

    # Lifelong goal completion preserves trace and grid.
    env_life, trace_life = trace_env_factory(
        _grid(targets_xy=[[[4, 5], [10, 10]], [[3, 3], [8, 9]]], max_episode_steps=10)
    )
    obs, _ = env_life.reset()
    grid = trace_life._grid()
    old_target = np.asarray(obs[0]["target_xy"]).copy()
    obs, _, term, trunc, _ = env_life.step([4, 0])
    assert not any(term) and not any(trunc) and trace_life._grid() is grid
    assert not np.array_equal(obs[0]["target_xy"], old_target)

    # Partial finish preserves trace; all-finish autoresets fresh.
    env_fin, trace_fin = trace_env_factory(
        _grid(on_target="finish", targets_xy=[[4, 5], [8, 9]], max_episode_steps=10)
    )
    env_fin.reset()
    grid = trace_fin._grid()
    _, _, term, _, _ = env_fin.step([4, 0])
    assert list(term) == [True, False] and trace_fin._grid() is grid
    obs, _, term, _, _ = env_fin.step([0, 4])
    assert all(term) and trace_fin._grid() is not grid
    _assert_first_frame(trace_fin, obs)


# --- FailedMoveCredit & target projection ---


class _StepEnv(gym.Env):
    def __init__(self, *, auto_reset=False):
        self.num_agents = 3
        self.action_space = gym.spaces.Discrete(5)
        self.observation_space = gym.spaces.Box(0, 1, shape=(1,), dtype=np.float32)
        self.grid = SimpleNamespace(positions_xy=np.array([[1, 1], [2, 2], [3, 3]]))
        self.auto_reset = auto_reset

    def step(self, actions):
        del actions
        if self.auto_reset:
            self.grid = SimpleNamespace(positions_xy=self.grid.positions_xy.copy())
        else:
            self.grid.positions_xy[2, 0] += 1
        return [{}] * 3, [-0.0003, -0.0001, 0.9999], [False] * 3, [self.auto_reset] * 3, [{}] * 3


def test_failed_move_credit_penalizes_only_blocked_moves_not_autoreset():
    env = FailedMoveCredit(gym.Wrapper(_StepEnv()))
    _, rewards, _, _, _ = env.step([4, 0, 2])
    np.testing.assert_allclose(rewards, [-0.0101, -0.0001, 0.9999], atol=1e-7)
    assert env.num_agents == 3 and env.is_multiagent is True

    auto = FailedMoveCredit(_StepEnv(auto_reset=True))
    _, rewards, _, truncated, _ = auto.step([4, 0, 2])
    assert rewards == [-0.0003, -0.0001, 0.9999] and truncated == [True] * 3


@pytest.mark.parametrize(
    "xy,target,radius,expected",
    [
        ((0, 0), (0, 0), 0, (0, 0)),
        ((0, 0), (1, -1), 1, (2, 0)),
        ((3, 4), (-100, 100), 5, (0, 10)),
        ((0, 0), (100, -100), 7, (14, 0)),
        ((0.5, 1.5), (0, 0), 5, (5, 3)),
        ((-0.5, -1.5), (0, 0), 5, (5, 7)),
    ],
)
def test_target_projection_and_observation_paths(xy, target, radius, expected):
    proj = get_square_target(*xy, *target, radius)
    assert proj.shape == (2 * radius + 1, 2 * radius + 1) and proj.dtype == np.float32
    assert proj.sum() == 1.0 and proj[expected] == 1.0

    size = 2 * radius + 1
    obs = {"obstacles": np.zeros((size, size), np.float32), "agents": np.zeros((size, size), np.float32), "xy": xy, "target_xy": target}
    matrix = MatrixObservationWrapper.to_matrix([obs])[0]["obs"][2]
    np.testing.assert_array_equal(matrix, proj)
    if radius == 5:
        sw = build_switcher_state([obs], [1], [4])["obs"][0, 2]
        np.testing.assert_array_equal(sw, matrix)


# --- Map registries & lazy loading ---


def test_map_registries_and_lazy_loading():
    assert sorted(p.name for p in (ROOT / "maps").glob("*.yaml")) == ["test.yaml", "train.yaml"]
    train = yaml.safe_load((ROOT / "maps/train.yaml").read_text(encoding="utf-8"))
    test = yaml.safe_load((ROOT / "maps/test.yaml").read_text(encoding="utf-8"))
    assert len(train) == 186 and len(test) == 36
    assert {
        "wc3-128x64-DustwallowKeys",
        "wc3-128x64-Icecrown",
        "wc3-128x64-PlunderIsle",
        "wc3-128x64-TimbermawHold",
    } <= set(test)

    # Fresh import must keep MAPS_REGISTRY lazy until accessed.
    proc = subprocess.run(
        [sys.executable, "-c", "from pomapf_env.wrappers import MAPS_REGISTRY; assert MAPS_REGISTRY._data is None; assert len(MAPS_REGISTRY) == 222"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
