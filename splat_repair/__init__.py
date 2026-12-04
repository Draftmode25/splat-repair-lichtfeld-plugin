"""Splat Repair for LichtFeld Studio -- plugin entry point.

Registers the panel (``ui.SplatRepairPanel``) and two capabilities, which
LichtFeld also exposes to automation/MCP clients:

* ``splat_repair.fast_fill``   -- Fast Fill the current Gaussian selection
* ``splat_repair.deep_fill``   -- Deep Fill it (``{"source": "lama"|"patch"|"viewport"|"auto"}``)

Each capability only *starts* the job (it runs on a worker thread) and
returns ``{"started": bool}``; the edit lands as one LichtFeld undo step.
"""
from __future__ import annotations

import sys

import lichtfeld as lf

from . import ui

PLUGIN_NAME = "splat_repair"
_classes = [ui.SplatRepairPanel]
_capabilities: list = []


def _start(fn, **settings):
    """Run ``fn`` on the UI thread (snapshots must be taken there) and report."""
    from .bridge import schedule_ui
    out = {"started": False}

    def go():
        def call():
            out["started"] = bool(fn())
            return ""
        jobs = ui.controller().jobs
        jobs.run_inline("capability", call)        # errors land in the panel's status line
        if jobs.state.error and not out["started"]:
            out["error"] = jobs.state.error
    try:
        import threading
        on_main = threading.current_thread() is threading.main_thread()
    except Exception:                                # noqa: BLE001
        on_main = False
    if on_main:
        go()
    else:
        schedule_ui(go)
        out["started"] = "scheduled"
    return out


def _cap_fast(args, ctx=None):
    c = ui.controller()
    for k, v in (args or {}).items():
        if hasattr(c.fast, k):
            setattr(c.fast, k, v)
    return _start(c.fast_fill)


def _cap_deep(args, ctx=None):
    c = ui.controller()
    for k, v in (args or {}).items():
        if hasattr(c.deep, k):
            setattr(c.deep, k, v)
    return _start(c.deep_fill)


def _register_capabilities():
    try:
        from lfs_plugins.capabilities import CapabilityRegistry, CapabilitySchema
    except Exception:                                # noqa: BLE001 - optional host feature
        return
    reg = CapabilityRegistry.instance()
    specs = [
        ("splat_repair.fast_fill", _cap_fast, "Fast Fill the selected Gaussians (Splat Repair)",
         {"engine": {"type": "string", "default": "auto"}, "density": {"type": "number", "default": 1.0}}),
        ("splat_repair.deep_fill", _cap_deep, "Deep Fill (LaMa) the selected Gaussians (Splat Repair)",
         {"source": {"type": "string", "default": "auto"}, "steps": {"type": "integer", "default": 250}}),
    ]
    for name, handler, desc, props in specs:
        try:
            reg.register(name=name, handler=handler, description=desc,
                         schema=CapabilitySchema(properties=props, required=[]),
                         plugin_name=PLUGIN_NAME, requires_gui=True)
            _capabilities.append(name)
        except Exception as e:                       # noqa: BLE001
            lf.log.warn("splat_repair: capability %s not registered: %s" % (name, e))


def on_load():
    for cls in _classes:
        lf.register_class(cls)
    _register_capabilities()
    lf.log.info("splat_repair loaded (engine: splat-repair splatcore)")


def on_unload():
    try:
        from lfs_plugins.capabilities import CapabilityRegistry
        CapabilityRegistry.instance().unregister_all_for_plugin(PLUGIN_NAME)
    except Exception:                                # noqa: BLE001
        pass
    _capabilities.clear()
    for cls in reversed(_classes):
        try:
            lf.unregister_class(cls)
        except Exception:                            # noqa: BLE001
            pass
    c = ui._CONTROLLER
    if c is not None and c.jobs.busy:
        c.jobs.cancel()                              # a running worker's result is dropped
    ui.reset_controller()
    # Hot reload: drop the vendored engine so edits to it are picked up. It is
    # imported as top-level ``splatcore`` (see engine/__init__.py). torch and
    # gsplat stay loaded -- CUDA extensions cannot be unloaded safely.
    for name in [m for m in sys.modules if m == "splatcore" or m.startswith("splatcore.")]:
        sys.modules.pop(name, None)
    lf.log.info("splat_repair unloaded")
