from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import yaml
from sample_factory.algo.utils.context import global_env_registry
from sample_factory.train import run_rl

import train_arpe as base_train
from agents.arpe import ARPEWeights
from learning.config import Environment
from pomapf_env.switcher import SwitcherEnv

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_NAME = "POMAPF-HSRR-v0"


def create_switcher_env(full_env_name, cfg=None, env_config=None, render_mode=None):
    del env_config, render_mode
    if full_env_name != ENV_NAME:
        raise ValueError(f"Switcher entrypoint cannot construct {full_env_name!r}.")
    environment = Environment(**cfg.full_config["environment"])
    declaration = cfg.full_config.get("candidate_policy")
    if not isinstance(declaration, dict):
        raise RuntimeError("Saved Switcher config has no candidate_policy paths.")
    return SwitcherEnv(
        grid_config=environment.grid_config,
        candidate_artifact=ARPEWeights.from_mapping(declaration, PROJECT_ROOT),
        candidate_device=environment.switcher_caar_device,
        max_planning_steps=environment.switcher_max_planning_steps,
    )


def register_switcher_components() -> None:
    base_train.register_custom_components()
    global_env_registry()[ENV_NAME] = create_switcher_env


def prepare_switcher_config(config: dict):
    payload = deepcopy(config)
    declaration = payload.pop("candidate_policy", None)
    if not isinstance(declaration, dict):
        raise ValueError("Switcher config requires candidate_policy.")
    artifact = ARPEWeights.from_mapping(declaration, PROJECT_ROOT)

    _, flat_config = base_train.validate_config(payload)
    if flat_config.encoder_custom != "switcher":
        raise ValueError("Switcher requires encoder_custom='switcher'.")
    if flat_config.env != ENV_NAME:
        raise ValueError(f"Switcher requires environment {ENV_NAME!r}.")
    if bool(flat_config.use_rnn):
        raise ValueError("Switcher must remain feed-forward.")
    flat_config.full_config["candidate_policy"] = artifact.as_dict()
    flat_config.candidate_policy = artifact.as_dict()
    return flat_config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train Switcher")
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--run_name")
    parser.add_argument("--train_dir")
    parser.add_argument("--train_for_env_steps", type=int)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)

    register_switcher_components()
    config = yaml.safe_load(Path(args.config_path).resolve().read_text(encoding="utf-8"))
    explicit = base_train.apply_cli_overrides(
        config,
        run_name=args.run_name,
        train_dir=args.train_dir,
        train_for_env_steps=args.train_for_env_steps,
    )
    flat_config = prepare_switcher_config(config)
    flat_config.use_env_info_cache = False
    flat_config.restart_behavior = "resume"
    if args.validate_only:
        print(
            json.dumps(
                {
                    "validated": True,
                    "experiment": flat_config.experiment,
                    "target_frames": int(flat_config.train_for_env_steps),
                    "workers": int(flat_config.num_workers),
                    "candidate_policy": flat_config.candidate_policy,
                    "num_agents": flat_config.full_config["environment"]["grid_config"]["num_agents"],
                },
                sort_keys=True,
            )
        )
        return 0
    explicit.update({"use_env_info_cache", "restart_behavior", "full_config"})
    base_train._sync_resume_cli_overrides(flat_config, explicit)
    return int(run_rl(flat_config))


if __name__ == "__main__":
    raise SystemExit(main())
