"""Repair engine: a thin, LichtFeld-agnostic adapter over Splat Repair's ``splatcore``.

Nothing in this package imports ``lichtfeld``. It takes plain NumPy arrays (a
:class:`Workspace`), runs one of Splat Repair's edits on a throw-away
:class:`splatcore.document.Document`, and hands back an :class:`EditResult`
that says which workspace indices to switch off and which brand-new Gaussians
to append. ``bridge.py`` turns that into LichtFeld scene edits.

Why a throw-away Document per edit, rather than one long-lived Document like
the Electron app keeps?

* Splat Repair's Document owns its own undo stack. Inside LichtFeld the undo
  stack belongs to the host (``lf.undo``): the user presses Ctrl+Z in the
  viewport, not in our panel. Two stacks over the same data drift apart the
  first time the user undoes something we did not do.
* So LichtFeld's scene is the single source of truth. Each edit snapshots it
  (positions, SH, the soft-delete mask = splatcore's ``alive`` flags), lets
  splatcore compute the edit on the snapshot, and the bridge applies the edit
  back through history-aware calls. Undo/redo is then LichtFeld's own.

The index conventions are splatcore's, unchanged: workspace index ``i`` is
splat ``i`` of the snapshot, the snapshot's range never changes, and an edit
is "these indices die" + "these new splats are appended". That is exactly
LichtFeld's ``soft_delete`` mask + a new splat node, which is why the mapping
is lossless.

The vendored engine is in ``engine/splatcore`` (Apache-2.0, (c) Nicolas Drum,
see ``engine/splatcore/NOTICE``). It is used verbatim; this module only adapts.
"""
from __future__ import annotations

import dataclasses
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

# splatcore uses relative imports throughout, so it only needs to be importable
# as a top-level package. Putting engine/ on sys.path makes ``import splatcore``
# resolve to the vendored copy (and keeps the upstream tests runnable as-is).
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from splatcore.io import SH_C0, SplatSet                    # noqa: E402
from splatcore.document import Document, Edit                # noqa: E402
from splatcore.repair import RepairParams, RepairError, NothingToFill  # noqa: E402

__all__ = [
    "SH_C0", "SplatSet", "Workspace", "EditResult", "RepairParams", "RepairError",
    "NothingToFill", "fast_fill", "deep_fill", "make_params",
    "volume_from_points", "UPSTREAM_COMMIT",
]

# The splat-repair commit the vendored engine was taken from.
UPSTREAM_COMMIT = "cef0d2c7ed9c44402bb59ec22b980117fa4c4162"


@dataclass
class Workspace:
    """What the engine may see and edit: one coordinate frame, stable indices.

    ``splats``: every Gaussian of the workspace in index order, dead ones
    included (they keep their index; splatcore masks them with ``alive``).
    ``alive``: False where LichtFeld's soft-delete mask is set.
    ``parts``: ``(key, start, count)`` per source node, laid end to end, so the
    bridge can split a workspace index back into (node, node index).
    """

    splats: SplatSet
    alive: np.ndarray
    parts: list = field(default_factory=list)

    def __post_init__(self):
        self.alive = np.asarray(self.alive, bool).ravel()
        if self.alive.shape[0] != self.splats.n:
            raise ValueError("alive has %d entries for %d splats" % (self.alive.shape[0], self.splats.n))
        if not self.parts:
            self.parts = [("base", 0, self.splats.n)]
        if sum(p[2] for p in self.parts) != self.splats.n:
            raise ValueError("the parts do not cover the workspace")

    @property
    def n(self) -> int:
        return self.splats.n

    def split(self, idx) -> dict:
        """Workspace indices -> ``{key: node-local indices}`` (ascending, unique)."""
        idx = np.unique(np.asarray(idx, np.int64).ravel())
        out = {}
        for key, start, count in self.parts:
            sel = idx[(idx >= start) & (idx < start + count)] - start
            if len(sel):
                out[key] = sel
        return out


@dataclass
class EditResult:
    """One edit, in workspace terms."""

    kind: str                    # "repair" | "delete"
    removed: np.ndarray          # workspace indices to soft-delete
    added: SplatSet              # new Gaussians to append (same frame as the workspace)
    info: dict = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def n_added(self) -> int:
        return self.added.n


# --------------------------------------------------------------------- params
def make_params(cls, given: Optional[dict]):
    """``cls(**given)`` without the keys ``cls`` has no field for.

    Same rule as splat-repair's ``server._params``: the UI may grow options
    faster than the engine, and an unknown key must not turn into a TypeError.
    """
    known = {f.name for f in dataclasses.fields(cls) if f.init}
    return cls(**{k: v for k, v in (given or {}).items() if k in known})


def volume_from_points(points, radius: float, view, depth: Optional[float] = None,
                       max_dabs: int = 400, seed: int = 0) -> Optional[dict]:
    """A splatcore "painted volume" (wire format, see ``splatcore/volume.py``) from points.

    Splat Repair's brush sends the volume the user painted, so a hole with no
    splats in it is still a hole. LichtFeld's selection is a set of splats,
    not a painted volume -- so we approximate one: a single-dab capsule (a
    squashed ball of ``radius``, ``depth`` along the view) on a subsample of
    the selected centres. With a radius of about the hole's own width this
    covers the empty middle of a ring selection as well.
    """
    p = np.asarray(points, np.float64).reshape(-1, 3)
    p = p[np.isfinite(p).all(1)]
    if not len(p) or not (radius > 0):
        return None
    v = np.asarray(view, np.float64).ravel()
    if v.shape != (3,) or not np.all(np.isfinite(v)) or np.linalg.norm(v) < 1e-12:
        v = np.array([0.0, 0.0, 1.0])
    v = v / np.linalg.norm(v)
    if len(p) > max_dabs:
        rng = np.random.default_rng(seed)
        p = p[rng.choice(len(p), max_dabs, replace=False)]
    d = float(depth if depth and depth > 0 else radius)
    rows = [[*a, *a, float(radius), d, 0, *v] for a in p.tolist()]
    return {"version": 1, "view": v.tolist(), "capsules": rows, "subtract": [], "regions": [],
            "exact": False}


# ---------------------------------------------------------------------- edits
def _document(ws: Workspace, *, objects: Optional[bool] = None,
              clear_under: Optional[bool] = None, backing_layer: Optional[bool] = None,
              fill_engine: Optional[str] = None) -> Document:
    d = Document(ws.splats)
    d.alive = ws.alive.copy()
    # Instance attributes shadow splatcore's class-level switches for this edit only.
    if objects is not None:
        d.object_select = bool(objects)
    if clear_under is not None:
        d.clear_under = bool(clear_under)
    if backing_layer is not None:
        d.backing_layer = bool(backing_layer)
    if fill_engine in ("auto", "copy", "image"):
        d.fill_engine = fill_engine
    return d


def _result(d: Document, e: Edit, t0: float) -> EditResult:
    """The edit ``e`` the Document just committed, as workspace indices + new splats.

    The Document started with an empty ``generated`` tail, so after one edit
    the tail *is* what this edit appended (``e.added`` of them).
    """
    removed = np.asarray(e.removed, np.int64).ravel()
    # Only indices of the snapshot can be removed: the tail did not exist before.
    removed = np.unique(removed[(removed >= 0) & (removed < d.n_base)])
    added = d.generated
    if added.n != e.added:
        added = added.take(np.arange(added.n - e.added, added.n))
    info = dict(e.info or {})
    return EditResult(kind=e.kind, removed=removed, added=added, info=info,
                      seconds=round(time.time() - t0, 3))


def _unit(view) -> Optional[list]:
    if view is None:
        return None
    v = np.asarray(view, np.float64).ravel()
    if v.shape != (3,) or not np.all(np.isfinite(v)) or np.linalg.norm(v) < 1e-12:
        return None
    return (v / np.linalg.norm(v)).tolist()


def fast_fill(ws: Workspace, selected, view=None, params: Optional[dict] = None, *,
              engine: str = "auto", objects: Optional[bool] = None,
              clear_under: Optional[bool] = None, backing_layer: Optional[bool] = None,
              volume: Optional[dict] = None) -> EditResult:
    """Splat Repair's **Fast Fill** (``Document.repair``) over workspace indices ``selected``.

    ``view``: the painting camera's forward direction in workspace coordinates
    (which side of a surface is the front). ``engine``: "copy" = the CPU
    transplant of whole Gaussians (``repair.py``), "image" = the picture fill
    (``imfill.py``, needs CUDA + gsplat), "auto" = image where it can run.
    ``params``: :class:`RepairParams` fields (density, roughness, feather, ...).
    """
    t0 = time.time()
    p = make_params(RepairParams, params)
    p.view = _unit(view)
    p.validate()
    d = _document(ws, objects=objects, clear_under=clear_under,
                  backing_layer=backing_layer, fill_engine=engine)
    e = d.repair(np.asarray(selected, np.int64), p, volume=volume, objects=objects)
    return _result(d, e, t0)


def deep_fill(ws: Workspace, selected, view=None, params: Optional[dict] = None,
              deep: Optional[dict] = None, *, fill: Optional[str] = None,
              views: int = 1, reference: Optional[dict] = None,
              objects: Optional[bool] = None, volume: Optional[dict] = None,
              on_progress: Optional[Callable[[str, float], None]] = None) -> EditResult:
    """Splat Repair's **Deep Fill** (``Document.deep_repair``).

    ``fill``: "lama" = splatcore renders a wide view of the patch with gsplat,
    LaMa inpaints it and the patch's splats are fitted to the picture;
    "patch" = the tight view around the patch; None = what splatcore picks
    ("lama" where a GPU and LaMa are present). ``reference``: a picture that
    was already filled elsewhere plus its camera (``image``, ``eye``,
    ``target``, ``up``, ``fov`` vertical degrees, all in workspace
    coordinates). The plugin's "Viewport" mode renders LichtFeld's own view,
    inpaints it with LaMa and passes it here.
    """
    from splatcore.deep import DeepParams
    t0 = time.time()
    p = make_params(RepairParams, params)
    p.view = _unit(view)
    p.validate()
    dp = make_params(DeepParams, deep)
    d = _document(ws, objects=objects)
    e = d.deep_repair(np.asarray(selected, np.int64), p, dp, on_progress=on_progress,
                      reference=reference, fill=fill, volume=volume,
                      views=max(int(views or 1), 1), objects=objects)
    return _result(d, e, t0)
