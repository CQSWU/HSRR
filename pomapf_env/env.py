from copy import deepcopy
from typing import Literal

import gymnasium as _gymnasium
from pogema import GridConfig
from pogema.envs import (
    CSRMetric,
    EpLengthMetric,
    ISRMetric,
    LifeLongAverageThroughputMetric,
    MultiTimeLimit,
    NonDisappearCSRMetric,
    NonDisappearEpLengthMetric,
    NonDisappearISRMetric,
    Pogema,
    PogemaCoopFinish,
    PogemaLifeLong,
    SumOfCostsAndMakespanMetric,
)
from pogema.integrations.sample_factory import (
    AutoResetWrapper,
    IsMultiAgentWrapper,
    MetricsForwardingWrapper,
)
from pogema.svg_animation.animation_wrapper import AnimationMonitor

from pomapf_env.wrappers import EnvAttributesWrapper, MultiMapWrapper, RewardShaping


class POMAPFConfig(GridConfig):
    integration: Literal["SampleFactory"] = "SampleFactory"
    collision_system: Literal["block_both", "soft", "priority"] = "block_both"
    observation_type: Literal["POMAPF", "MAPF"] = "POMAPF"


if not hasattr(_gymnasium.logger, "info"):
    _gymnasium.logger.info = lambda msg, *args: print(msg % args if args else msg)

if not hasattr(AnimationMonitor, "_patched_for_gymnasium"):
    AnimationMonitor.grid_config = property(lambda self: self.env.grid_config)
    AnimationMonitor._patched_for_gymnasium = True


class _MetricCompatMixin:
    @property
    def grid_config(self):
        return self.env.unwrapped.grid_config

    def get_num_agents(self):
        return self.grid_config.num_agents

    @property
    def was_on_goal(self):
        return self.env.unwrapped.was_on_goal


def _compat(wrapper_cls):
    return type(f"_{wrapper_cls.__name__}", (_MetricCompatMixin, wrapper_cls), {})


_BASE_ENVS = {
    "restart": (PogemaLifeLong, (_compat(LifeLongAverageThroughputMetric),)),
    "nothing": (
        PogemaCoopFinish,
        (
            _compat(NonDisappearISRMetric),
            _compat(NonDisappearCSRMetric),
            _compat(NonDisappearEpLengthMetric),
            _compat(SumOfCostsAndMakespanMetric),
        ),
    ),
    "finish": (
        Pogema,
        (_compat(ISRMetric), _compat(CSRMetric), _compat(EpLengthMetric)),
    ),
}
_TIME_LIMIT = _compat(MultiTimeLimit)


def _make_pogema_base(grid_config):
    if grid_config.on_target not in _BASE_ENVS:
        raise KeyError(f"Unknown on_target option: {grid_config.on_target}")
    env_cls, metric_wrappers = _BASE_ENVS[grid_config.on_target]
    env = _TIME_LIMIT(env_cls(grid_config=grid_config), grid_config.max_episode_steps)
    for wrapper in metric_wrappers:
        env = wrapper(env)
    return env


def make_pomapf(grid_config, auto_reset=True):
    grid_config = deepcopy(grid_config)
    grid_config.auto_reset = False
    env = _make_pogema_base(grid_config)
    env = IsMultiAgentWrapper(MetricsForwardingWrapper(env))
    env = RewardShaping(env)
    env = MultiMapWrapper(env)
    if auto_reset:
        env = AutoResetWrapper(env)
    return EnvAttributesWrapper(env)
