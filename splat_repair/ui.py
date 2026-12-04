"""The Splat Repair panel (an ``lf.ui.Panel`` tab in LichtFeld's right panel).

Immediate-mode ``draw(ui)`` only (LichtFeld's step-1 panel style), with an
interval update policy while a job runs so the progress bar moves. Widgets
used are those of ``RmlUILayout`` (docs/plugins/plugin-reference.md, "Layout
API"): ``heading``, ``label``, ``text_disabled``, ``text_wrapped``,
``button_styled``, ``checkbox``, ``slider_float``, ``slider_int``,
``combo``, ``input_float``, ``progress_bar``, ``collapsing_header``,
``separator``, ``same_line``, ``begin_disabled``/``end_disabled``.
"""
from __future__ import annotations

import time

import lichtfeld as lf

from . import deps
from .bridge import BridgeError
from .controller import Controller

_CONTROLLER: Controller | None = None


def controller() -> Controller:
    global _CONTROLLER
    if _CONTROLLER is None:
        _CONTROLLER = Controller()
    return _CONTROLLER


def reset_controller():
    global _CONTROLLER
    _CONTROLLER = None


FILL_ENGINES = [("auto", "Auto (GPU picture fill, else copy)"), ("copy", "Copy splats (CPU)"),
                ("image", "Picture fill (GPU)")]
FILL_MODES = [("auto", "Auto"), ("patch", "Patch"), ("rim", "Rim")]
SH_MODES = [("donor", "Keep donor SH"), ("flat", "Flat (drop view-dependence)")]
DEEP_SOURCES = [("auto", "Auto (recommended)"), ("lama", "LaMa wide view"),
                ("patch", "Tight patch view"), ("viewport", "Current viewport")]
INPAINTERS = [("auto", "Auto"), ("lama", "LaMa"), ("opencv", "OpenCV")]
BACKENDS = [("auto", "Auto"), ("gpu", "GPU"), ("cpu", "CPU (slow)")]


def _tip(ui, text):
    if text:
        ui.set_tooltip(text)


def _combo(ui, label, obj, attr, items, tooltip=""):
    keys = [k for k, _ in items]
    cur = keys.index(getattr(obj, attr)) if getattr(obj, attr) in keys else 0
    changed, idx = ui.combo(label, cur, [t for _, t in items])
    _tip(ui, tooltip)
    if changed:
        setattr(obj, attr, keys[idx])


def _check(ui, label, obj, attr, tooltip=""):
    changed, v = ui.checkbox(label, bool(getattr(obj, attr)))
    _tip(ui, tooltip)
    if changed:
        setattr(obj, attr, bool(v))


def _slider(ui, label, obj, attr, lo, hi, tooltip=""):
    changed, v = ui.slider_float(label, float(getattr(obj, attr)), lo, hi)
    _tip(ui, tooltip)
    if changed:
        setattr(obj, attr, float(v))


def _islider(ui, label, obj, attr, lo, hi, tooltip=""):
    changed, v = ui.slider_int(label, int(getattr(obj, attr)), lo, hi)
    _tip(ui, tooltip)
    if changed:
        setattr(obj, attr, int(v))


def _float(ui, label, obj, attr, tooltip=""):
    changed, v = ui.input_float(label, float(getattr(obj, attr)))
    _tip(ui, tooltip)
    if changed:
        setattr(obj, attr, max(float(v), 0.0))


class SplatRepairPanel(lf.ui.Panel):
    id = "splat_repair.main"
    label = "Splat Repair"
    space = lf.ui.PanelSpace.MAIN_PANEL_TAB
    order = 210
    poll_dependencies = {lf.ui.PollDependency.SCENE, lf.ui.PollDependency.SELECTION}
    # "interval" so a running job's progress repaints; on_update() returns
    # False when idle so the panel does no work between interactions.
    update_policy = "interval"
    update_interval_ms = 250

    def __init__(self):
        self._summary = None
        self._summary_key = None
        self._summary_t = 0.0
        self._status = None
        self._status_t = 0.0
        self._show_log = False
        self._was_busy = False

    @classmethod
    def poll(cls, context) -> bool:
        return True

    def on_update(self, doc):
        del doc
        return controller().jobs.busy

    # -- cached reads (draw runs often; the mask readback is O(N)) ------------
    def _selection(self):
        key = None
        try:
            from lfs_plugins.ui import RuntimeState
            key = (RuntimeState.scene_generation.value, RuntimeState.selection_generation.value)
        except Exception:                                 # noqa: BLE001
            key = None
        now = time.time()
        if self._summary is None or (key is not None and key != self._summary_key) or \
                (key is None and now - self._summary_t > 1.0):
            self._summary = controller().bridge.summary()
            self._summary_key, self._summary_t = key, now
        return self._summary

    def _deps(self):
        if self._status is None or time.time() - self._status_t > 2.0:
            self._status = deps.quick_status()
            self._status_t = time.time()
        return self._status

    def _draw_job_status(self, ui, c, names):
        st = c.jobs.state
        if st.name not in names:
            return
        if st.running:
            ui.text_disabled(st.stage)
            ui.progress_bar(st.fraction, "%d%%  %.0f s" % (st.fraction * 100, st.elapsed))
            if ui.button("Cancel##" + st.name):
                c.jobs.cancel()
        elif st.error:
            ui.text_colored("Error: " + st.error, (1.0, 0.45, 0.4, 1.0))
        elif st.message:
            ui.text_disabled(st.message)

    def _run(self, fn):
        c = controller()
        def go():
            r = fn()
            if r is False:
                raise BridgeError("Another Splat Repair job is still running.")
            return r if isinstance(r, str) else ""
        c.jobs.run_inline("action", go)
        self._summary = None

    # -- draw -------------------------------------------------------------
    def draw(self, ui):
        c = controller()
        busy = c.jobs.busy
        if self._was_busy and not busy:
            self._status = None
            self._summary = None
        self._was_busy = busy

        ui.heading("Splat Repair")
        _tip(ui, "Select splats around a defect in the viewport, then choose Fast Fill or Deep Fill.")

        # Keep scene details available on hover without spending panel height.
        s = self._selection()
        if s.error:
            ui.text_colored(s.error, (1.0, 0.55, 0.4, 1.0))
        elif s.total:
            ui.text_disabled("Selection: %s splats" % f"{s.total:,}")
            _tip(ui, "Selected splats to replace. Target: %s\n%s" % (s.target_name or "(none)",
                 "\n".join("%s: %s" % (name, f"{n:,}") for name, n in s.per_node.items())))
        elif c.jobs.state.error and c.jobs.state.name not in (
                "Fast Fill", "Deep Fill", "GPU check", "Deep Fill install", "LaMa weights"):
            ui.text_colored(c.jobs.state.error, (1.0, 0.45, 0.4, 1.0))
        else:
            ui.text_disabled("Select splats around a defect to begin.")
        ui.separator()

        self._draw_fast(ui, c, busy)
        self._draw_deep(ui, c, busy)
        self._draw_deps(ui, c, busy)
        self._draw_history(ui, c)

    def _draw_fast(self, ui, c, busy):
        opened = ui.collapsing_header("Fast Fill", default_open=False)
        _tip(ui, "Geometric repair that continues the surrounding surface with nearby splats.")
        if not opened:
            return
        self._draw_job_status(ui, c, {"Fast Fill"})
        ui.begin_disabled(busy)
        f = c.fast
        if ui.button_styled("Fast Fill selection", "primary"):
            self._run(c.fast_fill)
        _tip(ui, "Select the defect or a ring of splats around an empty hole, then run Fast Fill. "
                   "It extends nearby surface splats across the selection.")
        _combo(ui, "Engine##ff", f, "engine", FILL_ENGINES,
               "Choose automatic, geometric copy, or GPU picture fill.")
        _slider(ui, "Donor search reach##ff", f, "neighbourhood", 1.0, 8.0,
                "How far from the selection the fill searches for surface splats, in selection half-widths. "
                "A wider search can find better donors but may take longer.")
        _slider(ui, "New splat density##ff", f, "density", 0.25, 3.0,
                "Controls how densely the repaired patch is populated. Higher values add more splats.")
        _slider(ui, "Surface relief##ff", f, "roughness", 0.0, 1.0,
                "How much small-scale shape variation from donor splats is kept. Lower values smooth the patch.")
        _slider(ui, "Colour smoothing##ff", f, "color_smooth", 0.0, 1.0,
                "Blends donor colours toward the local surface colour. Higher values reduce visible colour seams.")
        _slider(ui, "Seam feather##ff", f, "feather", 0.0, 1.0,
                "Softens the patch boundary. Higher values blend over a wider edge.")
        _slider(ui, "Loaded scene context##ff", f, "context", 2.0, 12.0,
                "Maximum nearby scene crop, in selection half-widths. It expands automatically when donor search "
                "needs more room. Larger crops can take longer.")
        surface_open = ui.collapsing_header("Surface fit##ff")
        _tip(ui, "Advanced controls for fitting the repair to the shape and edge of the surface.")
        if surface_open:
            _combo(ui, "Fit mode##ff", f, "mode", FILL_MODES,
                   "Auto chooses a suitable patch or rim fit. Patch fills the selected area; Rim focuses on "
                   "continuing the surrounding edge.")
            _islider(ui, "Surface fit complexity##ff", f, "surface_degree", 1, 3,
                     "Polynomial degree used to estimate the surface. Higher values follow more complex curves "
                     "but can be less stable on small selections.")
            _check(ui, "Align copies to surface normal##ff", f, "turn_copies",
                   "Rotates copied splats to follow the fitted surface direction.")
            _check(ui, "Unfold across edges##ff", f, "unfold",
                   "Continues a fill across a detected fold or sharp surface transition.")
            _check(ui, "Respect surface edge##ff", f, "respect_edge",
                   "Keeps the fill from extending past a detected boundary of the surface.")
            _combo(ui, "View-dependent colour##ff", f, "sh_mode", SH_MODES,
                   "Keep donor view-dependent colour data, or flatten it for a more uniform appearance from different angles.")
            _check(ui, "Use viewport as front side##ff", f, "use_view",
                   "Uses the current camera direction to decide which side of the surface faces forward.")
            _check(ui, "Grow selection to object##ff", f, "objects",
                   "Expands the repair region to the connected object around the selection.")
            _check(ui, "Clear old splats under the fill##ff", f, "clear_under",
                   "Soft-deletes covered splats under the new surface to reduce overlap and flicker.")
            _check(ui, "Backing layer for distant views##ff", f, "backing_layer",
                   "Adds a sparse support layer that helps the repair look filled when viewed from farther away.")
            _check(ui, "Use selection footprint as hole##ff", f, "volume_from_selection",
                   "Treats the selection's shape as the hole volume. Useful for ring selections around empty space.")
            if f.volume_from_selection:
                _float(ui, "Footprint radius (0 = auto)##ff", f, "volume_radius",
                       "Thickness of the estimated hole volume in scene units. Zero estimates it from local splat spacing.")
        ui.end_disabled()

    def _draw_deep(self, ui, c, busy):
        opened = ui.collapsing_header("Deep Fill (LaMa)")
        _tip(ui, "Image guided repair. Requires Deep Fill packages and a supported compute backend.")
        if not opened:
            return
        self._draw_job_status(ui, c, {"Deep Fill"})
        ui.begin_disabled(busy)
        d = c.deep
        if ui.button_styled("Deep Fill selection", "primary"):
            self._run(c.deep_fill)
        _tip(ui, "Select the defect or a ring around an empty hole, frame the full area, then run Deep Fill. "
                   "It inpaints a rendered image and fits the repair to it. The geometric fill is kept if the fit is rejected.")
        _combo(ui, "Picture source##df", d, "source", DEEP_SOURCES,
               "Auto chooses a supported fill path. LaMa wide view gives the inpainter more surrounding context. "
               "Tight patch focuses on the repair area. Current viewport uses the image visible in LichtFeld, so frame the whole hole.")
        if d.source in ("auto", "lama"):
            _islider(ui, "Wide view count##df", d, "views", 1, 4,
                     "Number of camera angles LaMa fills in wide-view mode. One uses the straight-on view only. "
                     "Higher values add tilted views for folded or complex surfaces and increase runtime. "
                     "This is separate from the fit's held-out quality checks. It applies only when LaMa wide view "
                     "is selected or Auto chooses that path.")
        _islider(ui, "Fit iterations##df", d, "steps", 50, 600,
                 "Gradient optimization steps used to match splats to the inpainted image. More steps take longer "
                 "and do not always improve the result.")
        _islider(ui, "Mask grow (px)##df", d, "mask_grow", 0, 24,
                 "Expands the selected hole mask before inpainting, helping the generated image blend into its edge.")
        _combo(ui, "Inpainter##df", d, "inpainter", INPAINTERS,
               "Auto prefers LaMa and falls back to OpenCV when available. LaMa usually gives stronger structural fills.")
        _combo(ui, "Compute backend##df", d, "backend", BACKENDS,
               "GPU uses CUDA and is recommended. CPU avoids CUDA but can be much slower.")
        _check(ui, "Fit view-dependent colour##df", d, "train_sh",
               "Lets the fit adjust view-dependent colour coefficients. This can improve the match from the reference view.")
        ui.end_disabled()

    def _draw_deps(self, ui, c, busy):
        opened = ui.collapsing_header("Dependencies")
        _tip(ui, "Check or install the optional packages used by Deep Fill.")
        if not opened:
            return
        st = self._deps()
        missing = [label for label, ok in st["deep"].items() if not ok]
        ui.label("Base: %s" % ("Ready" if all(st["base"].values()) else "Missing packages"))
        _tip(ui, "Base packages: " + ", ".join(
            ("ready " if ok else "missing ") + label for label, ok in st["base"].items()))
        ui.label("Deep Fill packages: %s" % ("Ready" if not missing else "Packages missing"))
        _tip(ui, "Optional packages: " + ", ".join(
            ("ready " if ok else "missing ") + label for label, ok in st["deep"].items()) +
            "\nPackage status does not confirm CUDA or gsplat. Use the GPU check below for that.")
        g = c.gpu_status
        if g:
            ui.text_disabled("GPU / gsplat: %s" % ("Ready" if g.get("gpu") else "Not ready"))
            _tip(ui, "torch %s, CUDA %s\n%s" % (g.get("torch"), g.get("cuda"), g.get("gpuDetail")))
        else:
            ui.text_disabled("GPU / gsplat: Not checked")
            _tip(ui, "Run Check GPU / gsplat to verify the CUDA runtime and rasterizer.")
        ui.label("LaMa weights: %s" % ("Found" if st["lamaWeights"] else "Not installed"))
        _tip(ui, "LaMa model checkpoint path: " + st["lamaWeightsPath"])
        self._draw_job_status(ui, c, {"Deep Fill install", "GPU check", "LaMa weights"})
        ui.begin_disabled(busy)
        try:
            if missing and ui.button_styled("Install missing packages (~3 GB)", "warning"):
                self._status = None
                self._run(c.install_deep)
            _tip(ui, "Installs only the missing optional Deep Fill packages into the separate user-level environment. "
                       "This downloads several gigabytes.")
            if ui.button("Check GPU / gsplat"):
                self._run(c.check_gpu)
            _tip(ui, "Imports PyTorch, checks CUDA, and loads or compiles gsplat. The first check can take several minutes.")
            ui.same_line()
            if ui.button("Verify weights" if st["lamaWeights"] else "Download LaMa weights"):
                self._run(c.fetch_lama)
            _tip(ui, "Verifies the installed LaMa checkpoint or downloads it once, about 200 MB.")
        finally:
            ui.end_disabled()
        changed, v = ui.checkbox("Show log", self._show_log)
        _tip(ui, "Show recent dependency installation, GPU check, or model download messages.")
        if changed:
            self._show_log = bool(v)
        if self._show_log:
            for line in c.jobs.state.log[-40:]:
                ui.text_disabled(line[:200])
            if c.jobs.state.detail:
                ui.set_tooltip(c.jobs.state.detail[-2000:])

    def _draw_history(self, ui, c):
        opened = ui.collapsing_header("History")
        _tip(ui, "Recent repairs and undo controls.")
        if not opened:
            return
        if not c.history:
            ui.text_disabled("No repairs yet. Each repair is one step in LichtFeld's undo history (Ctrl+Z).")
        for e in reversed(c.history[-10:]):
            undo = "LichtFeld undo" if e.undo == "native" else "plugin undo"
            ui.bullet_text("%s: %d removed, %d added%s (%s)" % (e.label, e.removed, e.added,
                                                               (" -> " + e.node) if e.node else "", undo))
        try:
            name = lf.undo.get_undo_name() if lf.undo.can_undo() else ""
        except Exception:                                 # noqa: BLE001
            name = ""
        ui.begin_disabled(c.jobs.busy)
        try:
            if name:
                if ui.button("Undo: %s" % name):
                    lf.undo.undo()
                    self._summary = None
                _tip(ui, "Undo the latest action in LichtFeld's scene history.")
            if any(e.undo == "plugin" for e in c.history) and ui.button("Undo last (plugin)"):
                c.jobs.run_inline("undo", c.undo_plugin_last)
            if any(e.undo == "plugin" for e in c.history):
                _tip(ui, "Undo the most recent Splat Repair edit when native LichtFeld undo transactions are unavailable.")
        finally:
            ui.end_disabled()
