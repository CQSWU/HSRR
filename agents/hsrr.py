from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

import numpy as np
from pydantic import Extra, Field

from agents.arpe import ARPE, ARPEWeights
from agents.common import AlgoBase
from agents.controller import SwitcherController
from agents.switcher import Switcher, SwitcherConfig
from planning.aoreplan import AORePlanBranch


class HSRRConfig(AlgoBase, extra=Extra.forbid):
    name: Literal["HSRR"] = "HSRR"
    switcher: SwitcherConfig = SwitcherConfig()
    max_planning_steps: int = Field(10_000, gt=0)


class HSRR:
    def __init__(
        self,
        cfg: HSRRConfig,
        *,
        candidate: ARPEWeights | None = None,
        candidate_factory: Callable = ARPE,
        planner_factory: Callable = AORePlanBranch,
        switcher_factory: Callable = Switcher,
        controller_factory: Callable = SwitcherController,
    ):
        self.switcher = switcher_factory(cfg.switcher.copy(deep=True, update={"seed": cfg.seed}))
        if candidate is None:
            project_root = Path(__file__).resolve().parents[1]
            candidate = ARPEWeights.from_json(project_root / "configs" / "arpe.json", project_root)
        self.candidate = candidate_factory(candidate, seed=int(cfg.seed or 0), device=str(cfg.device))
        planner = planner_factory(max_steps=cfg.max_planning_steps, seed=cfg.seed)
        self.controller = controller_factory(self.candidate, planner)
        self.device = getattr(self.candidate, "device", cfg.device)

    def set_grid_config(self, grid_config):
        self.controller.set_grid_config(grid_config)

    def set_env(self, env):
        self.controller.set_env(env)

    def after_step(self, dones):
        self.controller.after_step(dones)

    def after_reset(self):
        self.controller.after_reset()
        self.switcher.after_reset()

    def act(self, observations, rewards=None, dones=None, infos=None):
        # Use ARPE for planner waits; skip Switcher when both branches already agree.
        prepared = self.controller.prepare_actions(observations, rewards, dones, infos)
        switch_allowed = np.asarray(prepared.switch_allowed_mask, dtype=bool)
        if not switch_allowed.any():
            return list(self.controller.resolve_actions(np.empty(0, dtype=np.int64)))

        if hasattr(prepared, "arpe_actions") and hasattr(prepared, "aoreplan_actions"):
            arpe_arr = np.asarray(prepared.arpe_actions, dtype=np.int64)
            ao_arr = np.asarray(prepared.aoreplan_actions, dtype=np.int64)
            disagree = switch_allowed & (arpe_arr != ao_arr)
            branches = np.ones(int(switch_allowed.sum()), dtype=np.int64)
            if disagree.any():
                chosen = self.switcher.choose(
                    {key: np.asarray(value)[disagree] for key, value in prepared.switcher_state.items()}
                )
                branches[disagree[switch_allowed]] = chosen
        else:
            branches = self.switcher.choose(
                {key: np.asarray(value)[switch_allowed] for key, value in prepared.switcher_state.items()}
            )
        return list(self.controller.resolve_actions(branches))


__all__ = ["HSRR", "HSRRConfig"]
