from typing import Optional

from pydantic import BaseModel

SUPPORTED_COLLISION_SYSTEMS = ("block_both", "soft", "priority")


def validate_collision_system(grid_config, owner: str) -> None:
    collision_system = getattr(grid_config, "collision_system", None)
    if collision_system not in SUPPORTED_COLLISION_SYSTEMS:
        raise ValueError(
            f"{owner} requires a supported collision system; received "
            f"collision_system={collision_system!r}, supported {SUPPORTED_COLLISION_SYSTEMS}."
        )


def resolve_device(requested):
    import torch

    if requested == "cpu":
        return torch.device("cpu")
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class AlgoBase(BaseModel):
    name: str = None
    device: str = "auto"
    seed: Optional[int] = 0
