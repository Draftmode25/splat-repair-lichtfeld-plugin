"""Marketplace entry point forwarding to the plugin implementation package."""

from .splat_repair import on_load, on_unload

__all__ = ["on_load", "on_unload"]
