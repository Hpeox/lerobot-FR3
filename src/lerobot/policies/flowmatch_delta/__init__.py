"""Folder-only native LeRobot policy registration."""

from .configuration_flowmatch_delta import FlowMatchDeltaConfig

__all__ = ["FlowMatchDeltaConfig", "FlowMatchDeltaPolicy"]


def __getattr__(name):
    if name == "FlowMatchDeltaPolicy":
        from .modeling_flowmatch_delta import FlowMatchDeltaPolicy

        return FlowMatchDeltaPolicy
    raise AttributeError(name)
