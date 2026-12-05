from typing import Literal

from pydantic import Extra, Field

from agents.common import AlgoBase, validate_collision_system
from planning.aoreplan import AORePlanBase, AORePlanWrapper


class AORePlanConfig(AlgoBase, extra=Extra.forbid):
    name: Literal["AORePlan"] = "AORePlan"
    max_planning_steps: int = Field(10_000, gt=0)


class AORePlan:
    def __init__(self, cfg: AORePlanConfig):
        self.cfg = cfg
        self._ao_wrapper = None

    def act(self, observations, rewards=None, dones=None, info=None):
        del rewards, dones, info
        actions = self._ao_wrapper.act(observations)
        self._ao_wrapper.commit_proposals([action is not None for action in actions])
        return actions

    def set_grid_config(self, grid_config):
        validate_collision_system(grid_config, "AORePlan")

    def after_step(self, dones):
        if all(dones):
            self._ao_wrapper = None

    def after_reset(self):
        base = AORePlanBase(max_steps=self.cfg.max_planning_steps, seed=self.cfg.seed)
        self._ao_wrapper = AORePlanWrapper(base, max_steps=self.cfg.max_planning_steps)
