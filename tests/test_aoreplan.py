import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from pogema import GridConfig, pogema_v0

import planning.aoreplan as ao
from agents.aoreplan import AORePlan, AORePlanConfig
from agents.controller import SwitcherController
from agents.hsrr import HSRR
from planning.aoreplan import AORePlanBase, AORePlanBranch, AORePlanWrapper, StaticAStarCheck
from planning.planner_python import planner as PythonPlanner
from pomapf_env.switcher import SwitcherEnv

MOVES = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
BACKENDS = [("python", PythonPlanner)]
if sys.platform != "win32":
    from planning.planner import planner as NativePlanner

    BACKENDS.append(("native", NativePlanner))

CURRENT, HISTORY, GOAL = (0, 0), (-1, 5), (0, 9)
NEAR_WALLS = {(0, col) for col in range(1, 6)} | {(-2, col) for col in range(6)}
WALLS = NEAR_WALLS | {(-1, 6)}


class FixedRng:
    def __init__(self, value=0.5):
        self.value = float(value)
        self.calls = 0

    def random(self):
        self.calls += 1
        return self.value

    def shuffle(self, actions):
        return None


class SequenceBase:
    def __init__(self, actions, coin=0.5):
        self.actions = iter(actions)
        self.rnd = FixedRng(coin)
        self.commits = []

    def act(self, observations):
        del observations
        val = next(self.actions)
        return list(val) if isinstance(val, (list, tuple)) else [val]

    def commit_proposals(self, mask):
        self.commits.append(tuple(bool(v) for v in mask))


class FixedStaticAStar:
    def __init__(self, action):
        self.action = action
        self.calls = 0

    def observe(self, observations):
        pass

    def get_action(self, index, observation):
        del index, observation
        self.calls += 1
        return self.action


class _DummyCandidate:
    def after_reset(self):
        pass

    def set_grid_config(self, config):
        self.grid_config = config

    def set_env(self, env):
        self.env = env

    def act(self, observations, *_args):
        return [3] * len(observations)


def local_obs(position=(5, 5), target=(5, 8), *, agent_actions=(), obstacle_actions=()):
    obstacles = np.zeros((11, 11), dtype=np.int8)
    agents = np.zeros((11, 11), dtype=np.int8)
    for action in agent_actions:
        di, dj = MOVES[action]
        agents[5 + di, 5 + dj] = 1
    for action in obstacle_actions:
        di, dj = MOVES[action]
        obstacles[5 + di, 5 + dj] = 1
    return {"obstacles": obstacles, "agents": agents, "xy": position, "target_xy": target}


def world_obs(position=CURRENT, target=GOAL, *, walls=WALLS, occupied=()):
    obstacles = np.zeros((11, 11), dtype=np.int8)
    agents = np.zeros_like(obstacles)
    for cells, out in ((walls, obstacles), (occupied, agents)):
        for r, c in cells:
            di, dj = r - position[0], c - position[1]
            if -5 <= di <= 5 and -5 <= dj <= 5:
                out[5 + di, 5 + dj] = 1
    return {"xy": tuple(position), "target_xy": tuple(target), "obstacles": obstacles, "agents": agents}


@pytest.fixture(params=BACKENDS, ids=[name for name, _ in BACKENDS])
def backend(request, monkeypatch):
    monkeypatch.setattr(ao, "planner", request.param[1])
    return request.param[1]


# --- Core AORePlan wrapper & branch semantics ---


def test_dynamic_planner_requests_best_move_and_handles_fallback():
    calls = []
    fake = SimpleNamespace(
        get_next_node=lambda value: calls.append(value) or None,
        update_obstacles=lambda *_a: None,
        proposal_failed=lambda *_a: False,
        observe_position=lambda *_a: None,
        plan_path=lambda *_a: None,
        release_failed_actions=lambda: None,
    )
    base = AORePlanBase(seed=0)
    base.planner = [fake]
    assert base.act([local_obs()]) == [None]
    assert calls == [True]

    wait_w = AORePlanWrapper(SequenceBase([None], coin=0.5))
    wait_w.static_astar = FixedStaticAStar(4)
    assert wait_w.act([local_obs()]) == [0]
    assert wait_w.static_astar.calls == 0

    rand_w = AORePlanWrapper(SequenceBase([None], coin=0.500001))
    rand_w.static_astar = FixedStaticAStar(4)
    assert rand_w.act([local_obs(agent_actions=(1,))]) == [1]
    assert rand_w.static_astar.calls == 0


def test_reverse_move_override_local_check_and_goal_wait():
    # Reverse triggers static A* once; subsequent waits cannot repeat the same reverse check.
    w = AORePlanWrapper(SequenceBase([1, 2, 2, 2]))
    w.static_astar = FixedStaticAStar(None)
    assert w.act([local_obs((5, 5))]) == [1]
    assert w.act([local_obs((4, 5))]) == [0]
    assert w.act([local_obs((4, 5))]) == [2]
    assert w.act([local_obs((4, 5))]) == [2]
    assert w.static_astar.calls == 1

    # Static A* move into a visible agent turns into wait and marks override.
    blocked = AORePlanWrapper(SequenceBase([1, 2]))
    blocked.static_astar = FixedStaticAStar(4)
    assert blocked.act([local_obs((5, 5))]) == [1]
    assert blocked.act([local_obs((4, 5), agent_actions=(4,))]) == [0]
    assert blocked.last_dynamic_override_mask == [True]

    # Static A* returning the same reverse move keeps dynamic feedback.
    same = AORePlanWrapper(SequenceBase([1, 2]))
    same.static_astar = FixedStaticAStar(2)
    assert same.act([local_obs((5, 5))]) == [1]
    assert same.act([local_obs((4, 5))]) == [2]
    assert same.last_dynamic_override_mask == [False]

    # At-goal returns explicit wait without calling static A*.
    goal_w = AORePlanWrapper(SequenceBase([None]))
    goal_w.static_astar = FixedStaticAStar(4)
    assert goal_w.act([local_obs((5, 5), (5, 5))]) == [0]
    assert goal_w.static_astar.calls == 0


def test_commit_and_branch_protocol():
    commits = []
    wrapper = AORePlanWrapper(
        SimpleNamespace(rnd=FixedRng(0.5), commit_proposals=lambda m: commits.append(m))
    )
    wrapper.last_dynamic_override_mask = [False, True, False, True]
    wrapper.commit_proposals([True, True, False, False])
    assert commits == [[True, False, False, False]]

    base = SequenceBase([[1], [2]])
    with patch("planning.aoreplan.AORePlanBase", return_value=base):
        branch = AORePlanBranch()
    branch._wrapper.static_astar = FixedStaticAStar(3)
    first = branch.propose([local_obs((5, 5))])
    assert set(first.__dataclass_fields__) == {"actions", "planned_mask"}
    assert first.actions == (1,)
    with pytest.raises(RuntimeError):
        branch.propose([local_obs((5, 5))])
    branch.commit([True])
    with pytest.raises(RuntimeError):
        branch.commit([True])
    second = branch.propose([local_obs((4, 5))])
    assert second.actions == (3,)
    branch.commit([True])
    assert base.commits == [(True,), (False,)]


# --- Failure cache admission & release ---


def _exhaust_four_directions(base):
    for action in range(1, 5):
        di, dj = MOVES[action]
        assert base.act([local_obs((0, 0), (2 * di, 2 * dj))]) == [action]
        base.commit_proposals([True])
    assert base.act([local_obs((0, 0), (0, 2))]) == [None]
    base.commit_proposals([False])


def test_randomized_failure_cache_admission_and_release(backend):
    declined = AORePlanBase(max_steps=1000, seed=0)
    declined.failure_cache_rnd = FixedRng(0.75)
    assert declined.act([local_obs((0, 0), (0, 2))]) == [4]
    declined.commit_proposals([True])
    assert declined.act([local_obs((0, 0), (0, 2))]) == [4]
    assert declined.failure_cache_rnd.calls == 1

    admitted = AORePlanBase(max_steps=1000, seed=0)
    admitted.failure_cache_rnd = FixedRng(0.25)
    assert admitted.act([local_obs((0, 0), (0, 2))]) == [4]
    admitted.commit_proposals([True])
    retry = admitted.act([local_obs((0, 0), (0, 2))])[0]
    assert retry is not None and retry != 4
    assert admitted.failure_cache_rnd.calls == 1

    # Exhausted cache releases on next query while preserving visible agents & static walls.
    base = AORePlanBase(max_steps=1000, seed=0)
    base.failure_cache_rnd = FixedRng(0.0)
    _exhaust_four_directions(base)
    assert base.act([local_obs((0, 0), (0, 2), agent_actions=(1, 2, 3, 4))]) == [None]
    base.commit_proposals([False])
    assert base.act([local_obs((0, 0), (0, 2))]) == [4]
    base.commit_proposals([False])

    # Static walls persist after exhaustion release.
    _exhaust_four_directions(base)
    assert base.act([local_obs((0, 0), (0, 2), obstacle_actions=(1, 2, 3, 4))]) == [None]
    base.commit_proposals([False])
    assert base.act([local_obs((0, 0), (0, 2))]) == [None]


def test_at_goal_cancel_and_per_agent_failure_isolation(backend):
    # At-goal None does not clear prior failures; cancelled proposal keeps prior failures.
    base = AORePlanBase(max_steps=1000, seed=0)
    base.failure_cache_rnd = FixedRng(0.0)
    assert base.act([local_obs((0, 0), (0, 2))]) == [4]
    base.commit_proposals([True])
    assert base.act([local_obs((0, 0), (0, 0))]) == [None]
    base.commit_proposals([False])
    assert base.act([local_obs((0, 0), (2, 0))]) == [2]
    base.commit_proposals([False])
    assert base.act([local_obs((0, 0), (2, 0))]) == [2]
    base.commit_proposals([False])
    candidate = base.act([local_obs((0, 0), (0, 2))])[0]
    assert candidate is not None and candidate != 4

    # Exhaustion release is per-agent.
    multi = AORePlanBase(max_steps=1000, seed=0)
    multi.failure_cache_rnd = FixedRng(0.0)
    for action in range(1, 5):
        di, dj = MOVES[action]
        batch = [local_obs((0, 0), (2 * di, 2 * dj)), local_obs((0, 0), (0, 2))]
        assert multi.act(batch)[0] == action
        multi.commit_proposals([True, action == 1])
    both = multi.act([local_obs((0, 0), (0, 2)), local_obs((0, 0), (0, 2))])
    assert both[0] is None and both[1] not in (None, 4)
    multi.commit_proposals([False, False])
    after = multi.act([local_obs((0, 0), (0, 2)), local_obs((0, 0), (0, 2))])
    assert after[0] == 4 and after[1] not in (None, 4)


# --- Static obstacle memory ---


def test_static_astar_accumulates_private_walls_and_resets_cleanly(backend):
    check = StaticAStarCheck(max_steps=1000)
    current = world_obs()
    check.observe([world_obs(HISTORY), world_obs(HISTORY, walls=NEAR_WALLS)])
    check.observe([current, current])
    assert check.get_action(0, current) == 2  # remembers remote wall (-1, 6)
    assert check.get_action(1, current) == 1  # never saw remote wall

    # Non-probe steps, at-goal steps, and target changes all preserve wall memory.
    wrapper = AORePlanWrapper(SequenceBase([3] * 5 + [2, 1]), max_steps=1000)
    wrapper.static_astar.get_action = Mock(wraps=wrapper.static_astar.get_action)
    for col in range(5, -1, -1):
        wrapper.act([world_obs((-1, col))])
    assert wrapper.static_astar.get_action.call_count == 0
    assert wrapper.act([current]) == [2]
    assert wrapper.static_astar.get_action.call_count == 1

    # Static queries ignore visible agents/failure cache and leave no pending feedback.
    obs_open = world_obs(target=(0, 2), walls=(), occupied=((0, 1),))
    iso = StaticAStarCheck(max_steps=1000)
    iso.observe([obs_open])
    assert iso.get_action(0, obs_open) == 4
    local = iso._planners[0]
    local.observe_position(CURRENT)
    local.update_obstacles([], [], (-5, -5))
    local.plan_path(CURRENT, (0, 2))
    assert ao._path_action(local.get_next_node(False)) == 4

    # Episode reset discards previous episode walls on both standalone & branch.
    policy = AORePlan(AORePlanConfig(max_planning_steps=1000))
    policy.after_reset()
    policy.act([world_obs(HISTORY, HISTORY)])
    old = policy._ao_wrapper.static_astar
    policy.after_reset()
    assert policy._ao_wrapper.static_astar is not old
    policy.act([current])
    assert policy._ao_wrapper.static_astar.get_action(0, current) == 1


# --- Collision systems & POGEMA integration ---


@pytest.mark.parametrize("collision", ["block_both", "soft"])
def test_collision_rules_across_standalone_hsrr_and_training_env(collision):
    policy = AORePlan(AORePlanConfig())
    policy.set_grid_config(SimpleNamespace(collision_system=collision))
    for _ in range(2):
        with patch("agents.aoreplan.AORePlanBase", lambda **_k: SequenceBase([1, 2])):
            policy.after_reset()
        policy._ao_wrapper.static_astar = FixedStaticAStar(4)
        assert policy.act([local_obs((5, 5))]) == [1]
        assert policy.act([local_obs((4, 5), agent_actions=(4,))]) == [0]
        policy.after_step([True])
        assert policy._ao_wrapper is None

    # HSRR & SwitcherEnv wait-bypass on locally blocked static action.
    with patch("planning.aoreplan.AORePlanBase", lambda **_k: SequenceBase([1, 2])):
        cfg = SimpleNamespace(collision_system=collision, seed=0, num_agents=1)
        hsrr = HSRR.__new__(HSRR)
        hsrr.controller = SwitcherController(_DummyCandidate(), AORePlanBranch())
        hsrr.set_grid_config(cfg)
        hsrr.controller.after_reset()
        hsrr.controller.aoreplan._wrapper.static_astar = FixedStaticAStar(4)
        hsrr.controller.prepare_actions([local_obs((5, 5))])
        hsrr.controller.resolve_actions([1])
        prep = hsrr.controller.prepare_actions([local_obs((4, 5), agent_actions=(4,))])
        assert prep.switch_allowed_mask == (False,)
        assert hsrr.controller.resolve_actions([]) == (3,)

        base_env = SimpleNamespace(grid_config=cfg, reset=lambda: ([local_obs((5, 5))], [{}]))
        env = SwitcherEnv(
            grid_config=cfg,
            candidate_artifact=SimpleNamespace(),
            candidate_factory=lambda *_a, **_k: _DummyCandidate(),
            planner_factory=AORePlanBranch,
            base_env_factory=lambda **_k: base_env,
        )
        env.reset()
        env.controller.aoreplan._wrapper.static_astar = FixedStaticAStar(4)
        env.controller.resolve_actions([1])
        prep = env.controller.prepare_actions([local_obs((4, 5), agent_actions=(4,))])
        assert prep.switch_allowed_mask == (False,)
        assert env.controller.resolve_actions([]) == (3,)


def test_supported_collision_system_validation():
    for owner in (AORePlan(AORePlanConfig()), SwitcherController(_DummyCandidate(), AORePlanBranch())):
        for collision in ("block_both", "soft", "priority"):
            owner.set_grid_config(SimpleNamespace(collision_system=collision))
        for bad in (SimpleNamespace(), SimpleNamespace(collision_system="unknown")):
            with pytest.raises(ValueError, match="collision"):
                owner.set_grid_config(bad)


@pytest.mark.parametrize("collision,moved", [("block_both", [False, True]), ("soft", [True, True])])
def test_pogema_following_behavior(collision, moved):
    env = pogema_v0(
        GridConfig(
            map="\n".join(["......."] * 7),
            agents_xy=[(2, 1), (2, 2)],
            targets_xy=[[(5, 5), (5, 4)], [(5, 4), (5, 5)]],
            num_agents=2,
            obs_radius=1,
            max_episode_steps=8,
            on_target="restart",
            collision_system=collision,
        )
    )
    try:
        env.reset()
        before = np.asarray(env.unwrapped.grid.get_agents_xy()).copy()
        env.step([4, 4])
        after = np.asarray(env.unwrapped.grid.get_agents_xy())
        assert np.any(after != before, axis=1).tolist() == moved
    finally:
        env.close()
