"""One entry point to build any of the three systems."""
from src.agents.single import build_single
from src.agents.supervisor import build_supervisor
from src.agents.swarm import build_swarm

MODES = {"single": build_single, "supervisor": build_supervisor, "swarm": build_swarm}


def build_team(mode: str, llm=None):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")
    return MODES[mode](llm)
