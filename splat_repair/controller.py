"""The plugin's actions: snapshot (UI thread) -> engine (worker) -> apply (UI thread).

``ui.py`` draws controls and calls these; ``__init__.py`` also exposes them as
LichtFeld capabilities (and therefore MCP tools) so they can be scripted.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

from . import deps
from . import engine
from .engine import convert
from .bridge import BridgeError, SceneBridge, Snapshot, schedule_ui
from .jobs import JobRunner


# ------------------------------------------------------------------ settings
@dataclass
class FastFillSettings:
    engine: str = "auto"               # "auto" | "copy" (CPU) | "image" (GPU picture fill)
    mode: str = "auto"                 # RepairParams.mode: "auto" | "patch" | "rim"
    neighbourhood: float = 3.0         # donor search reach, x the hole half-width
    density: float = 1.0               # rim splat density multiplier
    roughness: float = 1.0             # 0 glassy .. 1 keep donor relief
    color_smooth: float = 0.5          # 0 donor DC verbatim .. 1 local mean
    feather: float = 0.25              # seam fade, share of the half-width
    surface_degree: int = 2            # fitted height-field polynomial degree (1..3)
    turn_copies: bool = True           # turn copies with the surface (normal alignment)
    unfold: bool = True                # unroll folds/edges and copy along them
    respect_edge: bool = True          # never fill past the surface's own edge
    sh_mode: str = "donor"             # "donor" keeps donor SH, "flat" drops view dependence
    objects: bool = True               # grow the selection to the object it covers
    clear_under: bool = True           # remove old splats left under the new skin
    backing_layer: bool = True         # sparse large-splat layer for zoomed-out views
    use_view: bool = True              # use the viewport camera as the "front" side
    volume_from_selection: bool = False  # treat the selection footprint as a painted volume
    volume_radius: float = 0.0         # world units; 0 = automatic (2x median NN spacing)
    seed: int = 0
    context: float = 4.5               # workspace crop: selection box grown by this x its half-size

    def crop_context(self) -> float:
        # never less than the donor reach (neighbourhood is in half-widths) plus a margin
        return max(float(self.context), float(self.neighbourhood) + 1.5)

    def repair_params(self) -> dict:
        return {k: getattr(self, k) for k in (
            "mode", "neighbourhood", "density", "roughness", "color_smooth", "feather",
            "surface_degree", "turn_copies", "unfold", "respect_edge", "sh_mode", "seed")}


@dataclass
class DeepFillSettings:
    source: str = "auto"               # "auto" | "lama" (wide view) | "patch" (tight) | "viewport"
    views: int = 1                     # wide view: straight view plus optional tilted views
    steps: int = 250                   # gradient steps of the fit
    mask_grow: int = 6                 # px the inpaint mask grows past the hole
    inpainter: str = "auto"            # "auto" | "lama" | "opencv"
    backend: str = "auto"              # "auto" | "gpu" | "cpu"
    train_sh: bool = True
    max_render: int = 1536             # viewport mode: render size cap (px)

    def deep_params(self) -> dict:
        return {"steps": int(self.steps), "mask_grow": int(self.mask_grow),
                "inpainter": self.inpainter, "backend": self.backend, "train_sh": bool(self.train_sh)}


@dataclass
class HistoryEntry:
    label: str
    removed: int
    added: int
    node: Optional[str]
    seconds: float
    undo: str                          # "native" (lf.undo) | "plugin"
    when: float = field(default_factory=time.time)
    revert: Optional[object] = None


# ---------------------------------------------------------------- controller
class Controller:
    def __init__(self):
        self.bridge = SceneBridge()
        self.jobs = JobRunner(schedule_ui)
        self.fast = FastFillSettings()
        self.deep = DeepFillSettings()
        self.history: list = []
        self.gpu_status: Optional[dict] = None
        self.last_info: dict = {}

    # -- shared -----------------------------------------------------------
    def _apply(self, snap: Snapshot, label: str):
        def apply(result: engine.EditResult) -> str:
            report = self.bridge.apply(snap, result, "Splat Repair: " + label)
            self.last_info = result.info
            self.history.append(HistoryEntry(label, report["removed"], report["added"], report["node"],
                                             result.seconds, report["undo"], revert=report.get("revert")))
            del self.history[:-30]
            mode = result.info.get("mode") or result.info.get("engine") or result.kind
            fallback = result.info.get("imageFallback")
            msg = "%s: removed %d, added %d splats (%s, %.1f s)%s" % (
                label, report["removed"], report["added"], mode, result.seconds,
                "" if report["undo"] == "native" else " -- revert with 'Undo last (plugin)'")
            if fallback:
                msg += "\nPicture fill not used: %s" % fallback
            if label == "Deep Fill":
                if result.info.get("deep") is False:
                    reason = result.info.get("rejected") or "the deep fit did not improve the geometric fill"
                    msg += "\nDeep Fill was not applied; the geometric fill was kept: %s" % reason
                elif result.info.get("deep") is True:
                    details = [x for x in (result.info.get("inpainter"), result.info.get("backend")) if x]
                    if details:
                        msg += "\nDeep Fill applied: %s" % ", ".join(map(str, details))
            for w in (result.info.get("warnings") or [])[:3]:
                msg += "\n" + str(w)
            return msg
        return apply

    def _view(self, snap: Snapshot, use: bool = True):
        return snap.camera.forward if (use and snap.camera is not None) else None

    @staticmethod
    def _spacing(xyz: np.ndarray) -> float:
        from scipy.spatial import cKDTree
        p = np.asarray(xyz, np.float64)
        if len(p) < 4:
            return 0.0
        sub = p if len(p) <= 20000 else p[np.random.default_rng(0).choice(len(p), 20000, replace=False)]
        d, _ = cKDTree(sub).query(sub, k=2)
        return float(np.median(d[:, 1]))

    # -- Fast Fill ----------------------------------------------------------
    def fast_fill(self) -> bool:
        s = self.fast
        snap = self.bridge.snapshot(need_selection=True, context=s.crop_context())
        view = self._view(snap, s.use_view)
        volume = None
        if s.volume_from_selection:
            pts = snap.workspace.splats.xyz[snap.selected]
            r = s.volume_radius or 2.0 * self._spacing(pts)
            volume = engine.volume_from_points(pts, r, view if view is not None else [0, 0, 1])

        def compute(progress):
            progress("fitting surface and copying splats (%s splats in reach)" % f"{snap.workspace.n:,}", 0.1)
            return engine.fast_fill(snap.workspace, snap.selected, view, s.repair_params(),
                                    engine=s.engine, objects=s.objects, clear_under=s.clear_under,
                                    backing_layer=s.backing_layer, volume=volume)
        return self.jobs.start("Fast Fill", compute, self._apply(snap, "Fast Fill"))

    # -- Deep Fill ----------------------------------------------------------
    def deep_fill(self) -> bool:
        st = deps.quick_status()
        d = self.deep
        has_lama, has_cv = st["deep"]["simple-lama-inpainting"], st["deep"]["opencv (fallback inpainter)"]
        if not st["deep"]["torch (CUDA)"] and d.backend != "cpu":
            raise BridgeError("Deep Fill needs PyTorch (CUDA). Open 'Dependencies' and install the "
                              "Deep Fill packages, or set Backend to 'cpu' (slow: minutes).")
        if not (has_lama or has_cv):
            raise BridgeError("Deep Fill needs an inpainter: LaMa (simple-lama-inpainting) or OpenCV. "
                              "Install the Deep Fill packages under 'Dependencies'.")
        snap = self.bridge.snapshot(need_selection=True, context=self.fast.crop_context())
        view = self._view(snap, True)
        fill = None if d.source == "auto" else d.source
        reference_job = None
        if fill == "viewport":
            if snap.camera is None:
                raise BridgeError("Viewport mode needs a viewport camera.")
            image, (w, h) = self.bridge.render_view_u8(d.max_render)      # UI thread
            cam = snap.camera
            cam = type(cam)(eye=cam.eye, forward=cam.forward, up=cam.up, right=cam.right,
                            fov_y=cam.fov_y, width=w, height=h)
            reference_job = (image, cam)
            fill = "patch"

        def compute(progress):
            reference = None
            if reference_job is not None:
                image, cam = reference_job
                reference = self._viewport_reference(snap, image, cam, progress)
            return engine.deep_fill(snap.workspace, snap.selected, view,
                                    self.fast.repair_params(), d.deep_params(), fill=fill,
                                    views=d.views, reference=reference, objects=self.fast.objects,
                                    on_progress=progress)
        return self.jobs.start("Deep Fill", compute, self._apply(snap, "Deep Fill"))

    def _viewport_reference(self, snap: Snapshot, image: np.ndarray, cam, progress) -> dict:
        """LichtFeld's own render of the view + hole mask -> inpainted picture + its camera.

        The picture is what splat-repair calls a ``reference`` (its Photoshop
        path): the deep fit maps it onto the patch's own reference camera
        (``deep._reproject``), so it needs to show the whole hole but not be
        pixel-aligned with splatcore's renderer.
        """
        deps.activate_deep_env()
        from splatcore.deep import load_inpainter
        progress("hole mask", 0.15)
        s = snap.workspace.splats
        sel = snap.selected
        mask = convert.hole_mask(cam, s.xyz[sel], s.sigma[sel], grow=int(self.deep.mask_grow))
        if not mask.any():
            raise BridgeError("The selection is not in view: frame the hole in the viewport first.")
        progress("inpainting the viewport", 0.25)
        fn, name = load_inpainter(self.deep.inpainter)
        filled = fn(image, (mask * 255).astype(np.uint8))
        _, z = cam.project(s.xyz[sel])
        dist = float(np.median(z[z > 0])) if np.any(z > 0) else 1.0
        self.last_info = {"inpainter": name, "maskPixels": int(mask.sum())}
        return {"image": np.asarray(filled, np.uint8), "eye": cam.eye.tolist(),
                "target": cam.target(dist).tolist(), "up": cam.up.tolist(), "fov": cam.fov_y}

    # -- dependencies -------------------------------------------------------
    def check_gpu(self) -> bool:
        def compute(progress):
            progress("importing torch / compiling gsplat (first time: minutes)", 0.2)
            return deps.probe_gpu()

        def apply(res):
            self.gpu_status = res
            return "GPU: %s -- %s" % ("ready" if res.get("gpu") else "not available", res.get("gpuDetail"))
        return self.jobs.start("GPU check", compute, apply)

    def install_deep(self) -> bool:
        def compute(progress):
            progress("installing (about 3 GB)", 0.05)
            return deps.install_deep(self.jobs.log, lambda: self.jobs.state.cancelled)
        return self.jobs.start("Deep Fill install", compute,
                               lambda ok: "Deep Fill packages installed." if ok else "Install stopped.")

    def fetch_lama(self) -> bool:
        return self.jobs.start("LaMa weights", lambda progress: deps.lama_weights(self.jobs.log),
                               lambda path: "LaMa weights ready: %s" % path)

    # -- plugin-local history (only used when lf.undo.transaction is missing) --
    def undo_plugin_last(self) -> str:
        for e in reversed(self.history):
            if e.undo == "plugin" and e.revert is not None:
                e.revert()
                e.revert = None
                e.undo = "reverted"
                return "Reverted: %s" % e.label
        return "Nothing to revert (edits made through LichtFeld's undo stack are undone with Ctrl+Z)."

    def settings_dict(self) -> dict:
        return {"fast": asdict(self.fast), "deep": asdict(self.deep)}
