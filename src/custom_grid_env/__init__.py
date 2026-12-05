"""Custom Grid Environment package.

This package provides a Gymnasium-based environment with an agent and a ghost,
along with utilities for rendering, particle filtering, and AI agent interfaces.
"""

import importlib.metadata as _metadata

from .actions import Action
from .env import CustomGridEnv
from .interface import AgentInterface
from .agents.base_agent import Agent

# Single source of truth is pyproject.toml; the fallback only applies when the
# package is run from source without being installed.
try:
    __version__ = _metadata.version("custom_grid_env")
except _metadata.PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0+unknown"

__all__ = ["Action", "CustomGridEnv", "AgentInterface", "Agent", "__version__"]
