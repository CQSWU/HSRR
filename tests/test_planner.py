import sys

import pytest

from planning.aoreplan import planner as ActivePlanner
from planning.planner_python import INF, planner as PythonPlanner

START = (0, 0)
GOAL = (0, 2)
FIRST_STEP = (0, 1)
MOVED_START = (0, 2)


def _new_planner(cls=PythonPlanner, steps=100):
    local = cls(steps)
    local.update_obstacles([], [], START)
    return local


def test_python_planner_next_node_and_failed_step_caching():
    local = _new_planner()
    local.plan_path(START, GOAL)
    assert local.get_next_node(False) == (START, FIRST_STEP)
    assert local.desired_position == FIRST_STEP

    local.observe_position(START)
    assert FIRST_STEP in local.bad_actions
    assert GOAL not in local.bad_actions


def test_relative_obstacles_and_dynamic_agents_block_expected_cells():
    shifted_start, shifted_goal = (10, 10), (10, 12)
    static_p = PythonPlanner(100)
    static_p.update_obstacles([(0, 1)], [], shifted_start)
    static_p.plan_path(shifted_start, shifted_goal)
    step = static_p.get_next_node(False)[1]
    assert step != (10, 11) and step[0] < INF

    dynamic_p = _new_planner()
    dynamic_p.update_obstacles([], [(0, 1)], START)
    dynamic_p.plan_path(START, GOAL)
    dyn_step = dynamic_p.get_next_node(False)[1]
    assert dyn_step != FIRST_STEP and dyn_step[0] < INF


def test_blocked_and_limited_search_sentinels():
    blocked = _new_planner()
    blocked.update_obstacles([(0, 1), (1, 0), (-1, 0), (0, -1)], [], START)
    blocked.plan_path(START, GOAL)
    assert blocked.get_next_node(False) == (START, (INF, INF))

    limited = PythonPlanner(2)
    limited.plan_path(START, (0, 3))
    assert limited.get_next_node(True) == (START, FIRST_STEP)
    assert limited.get_next_node(False) == (START, (INF, INF))


def test_execution_feedback_transitions_on_active_backend():
    # Cancelled proposal is not learned as failed.
    cancelled = _new_planner(ActivePlanner)
    cancelled.observe_position(START)
    cancelled.plan_path(START, GOAL)
    assert cancelled.get_next_node(False)[1] == FIRST_STEP
    cancelled.cancel_desired()
    cancelled.update_obstacles([], [], START)
    cancelled.observe_position(START)
    cancelled.plan_path(START, GOAL)
    assert cancelled.get_next_node(False)[1] == FIRST_STEP

    # Uncancelled failure avoids the failed destination and survives refreshes/extra observes.
    failed = _new_planner(ActivePlanner)
    failed.plan_path(START, GOAL)
    assert failed.get_next_node(False)[1] == FIRST_STEP
    failed.update_obstacles([], [], START)
    failed.observe_position(START)
    failed.update_obstacles([], [], START)
    failed.observe_position(START)
    failed.plan_path(START, GOAL)
    detour = failed.get_next_node(False)[1]
    assert detour != FIRST_STEP and detour[0] < INF

    # Successful move clears failure state and advances toward goal.
    moved = _new_planner(ActivePlanner)
    moved.plan_path(START, GOAL)
    assert moved.get_next_node(False)[1] == FIRST_STEP
    moved.update_obstacles([], [], FIRST_STEP)
    moved.observe_position(FIRST_STEP)
    moved.plan_path(FIRST_STEP, GOAL)
    assert moved.get_next_node(False)[1] == GOAL

    # Failure memory does not persist as a ghost obstacle at a new start.
    ghost = _new_planner(ActivePlanner)
    ghost.plan_path(START, GOAL)
    assert ghost.get_next_node(False)[1] == FIRST_STEP
    ghost.update_obstacles([], [], START)
    ghost.observe_position(START)
    for _ in range(2):
        ghost.update_obstacles([], [], MOVED_START)
        ghost.observe_position(MOVED_START)
        ghost.plan_path(MOVED_START, START)
        assert ghost.get_next_node(False)[1] == FIRST_STEP
        ghost.cancel_desired()


def _backend_trace(backend, steps, cache_failure):
    local = backend(steps)
    border = [(i, j) for i in range(7) for j in range(7) if i in (0, 6) or j in (0, 6)]
    start, goal = (3, 1), (3, 5)
    local.update_obstacles(border + [(3, 3)], [], (0, 0))
    trace = []
    for occupied in ([], [(2, 1)], []):
        local.update_obstacles([], occupied, (0, 0))
        trace.append(local.proposal_failed(start))
        local.observe_position(start, cache_failure)
        local.plan_path(start, goal)
        trace.append(local.get_next_node(True))
    local.cancel_desired()
    trace.append(local.proposal_failed(start))
    local.observe_position(start, cache_failure)
    local.release_failed_actions()
    local.plan_path(start, goal)
    trace.append(local.get_next_node(False))
    local.update_static_path(start, goal)
    trace.append(local.get_next_node(False))
    local.cancel_desired()

    local.update_obstacles([(0, 1)], [], start)
    moved = (2, 1)
    local.observe_position(moved, cache_failure)
    local.update_obstacles([], [], moved)
    local.plan_path(moved, goal)
    trace.append(local.get_next_node(True))
    local.update_obstacles([(1, 0), (-1, 0), (0, 1), (0, -1)], [], moved)
    local.observe_position(moved, cache_failure)
    local.plan_path(moved, goal)
    trace.extend([local.get_next_node(True), local.get_next_node(False)])
    return trace


@pytest.mark.skipif(sys.platform == "win32", reason="Native backend is not used on Windows")
@pytest.mark.parametrize("steps", [1, 2, 8, 100])
@pytest.mark.parametrize("cache_failure", [False, True])
def test_native_and_python_backends_match_state_transition_trace(steps, cache_failure):
    assert _backend_trace(PythonPlanner, steps, cache_failure) == _backend_trace(
        ActivePlanner, steps, cache_failure
    )
