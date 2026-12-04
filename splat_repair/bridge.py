"""Translation layer between LichtFeld Studio's scene and the repair engine.

Threading contract (LichtFeld runs plugin ``draw()``/button handlers on the UI
thread; ``lf.ui.schedule_on_ui_thread`` brings work back there):

1. :meth:`SceneBridge.snapshot` -- **UI thread**. Copies the target node(s)
   to owned NumPy arrays (``Tensor.numpy()`` releases the GIL during the
   transfer), reads the selection mask and the viewport camera. After this
   nothing on the worker touches LichtFeld objects.
2. ``engine.fast_fill`` / ``deep_fill`` -- **worker thread**,
   pure NumPy/SciPy (+ torch/gsplat for Deep Fill).
3. :meth:`SceneBridge.apply` -- **UI thread** again, via
   ``schedule_on_ui_thread``. Re-validates that the scene still matches the
   snapshot, then applies the edit as ONE undo step::

       with lf.undo.transaction("Splat Repair: Fast Fill") as tx:
           scene.add_splat(...)          # native, history-aware ("Add Splat")
           scene.set_node_transform(...) # native, history-aware
           tx.add(undo=undelete, redo=soft_delete)   # tx.add() runs redo now

   ``SplatData.soft_delete``/``undelete`` do not record history themselves
   (``py_splat_data.cpp``), hence the explicit undo/redo pair. Ctrl+Z in
   LichtFeld removes the patch node and restores the deleted splats together.

Index stability (splat-repair's "alive flag" convention, mapped 1:1):

* The original node is never rewritten. A repair only flips its soft-delete
  mask, so every original index keeps meaning the same splat.
* New Gaussians go into a new splat node ("<source> · repair N") created with
  the same parent and local transform as the source, i.e. the same frame.
  That is splat-repair's "appended tail", one node per edit.
* Later edits see the source node *and* its earlier patch nodes as one
  workspace, so a fill next to an earlier fill can copy from it and remove
  parts of it.
"""
from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

import lichtfeld as lf

from .engine import SplatSet, Workspace, EditResult
from .engine import convert

PATCH_TAG = " · repair"            # suffix of the nodes this plugin creates
_patch_counter = itertools.count(1)

# uuid of a patch node -> uuid of the node it repairs. Survives hot reload
# poorly by design (module state); name matching is the fallback.
_PATCH_SOURCE: dict = {}
_LOCK = threading.Lock()


class BridgeError(RuntimeError):
    """A user-facing problem: no scene, nothing selected, the scene changed."""


# ---------------------------------------------------------------- helpers
def _np(t) -> Optional[np.ndarray]:
    """LichtFeld Tensor (CPU or CUDA) -> owned NumPy array."""
    if t is None:
        return None
    if isinstance(t, np.ndarray):
        return t
    if getattr(t, "is_cuda", False):
        t = t.cpu()
    return np.asarray(t.numpy())


def _tensor(a: np.ndarray, device: str = "cuda"):
    t = lf.Tensor.from_numpy(np.ascontiguousarray(a))
    return t.cuda() if device == "cuda" else t


def _scene():
    scene = lf.get_scene()
    if scene is None or (hasattr(scene, "is_valid") and not scene.is_valid()):
        raise BridgeError("No scene is loaded.")
    return scene


def _is_splat(node) -> bool:
    try:
        return node.type == lf.scene.NodeType.SPLAT
    except AttributeError:                       # older builds expose NodeType at lf.*
        return str(node.type).endswith("SPLAT")


def _key(node) -> str:
    return str(getattr(node, "uuid", "") or node.name)


def _node_by_key(scene, key: str):
    getter = getattr(scene, "get_node_by_uuid", None)
    node = getter(key) if getter else None
    return node if node is not None else scene.get_node(key)


# --------------------------------------------------------------- snapshot
@dataclass
class PartMeta:
    key: str            # node uuid
    name: str
    count: int          # node gaussian count at snapshot time (validated before apply)
    rows: np.ndarray = None   # node indices of this part's workspace splats (ascending)


@dataclass
class Snapshot:
    """Everything a worker needs, owned by Python; plus what apply re-validates."""

    workspace: Workspace
    parts: list                          # [PartMeta] in workspace order
    source_key: str
    source_name: str
    source_parent: int
    source_local: np.ndarray             # 4x4 row-major local transform
    source_world: np.ndarray             # 4x4 row-major world transform
    sh_degree: int
    selected: np.ndarray                 # workspace indices
    camera: Optional[convert.LocalCamera]
    scene_scale: float = 1.0
    info: dict = field(default_factory=dict)


@dataclass
class SelectionSummary:
    total: int = 0
    per_node: dict = field(default_factory=dict)          # name -> count
    target_name: str = ""
    error: str = ""


class SceneBridge:
    """Stateless view of the LichtFeld scene for the repair panel."""

    # -- selection --------------------------------------------------------
    def splat_nodes(self, scene=None) -> list:
        scene = scene or _scene()
        return [n for n in scene.get_nodes() if _is_splat(n)]

    def selection_per_node(self, scene=None) -> dict:
        """``{node uuid: node-local selected indices}`` from the global mask."""
        scene = scene or _scene()
        mask = scene.selection_mask
        if mask is None:
            return {}
        nodes = self.splat_nodes(scene)
        slices = convert.selection_slices((_key(n), n.gaussian_count) for n in nodes)
        m = _np(mask)
        total = sum(s.count for s in slices)
        if m.shape[0] != total:
            # The documented layout is "every splat node, scene order". If a
            # build ever changes that we must not guess: refuse loudly.
            raise BridgeError(
                "Selection mask has %d entries but the splat nodes hold %d gaussians; "
                "the scene layout changed under the plugin (try again after the "
                "viewport has refreshed)." % (m.shape[0], total))
        return convert.selected_per_node(m, slices)

    def summary(self) -> SelectionSummary:
        try:
            scene = _scene()
            per = self.selection_per_node(scene)
            names = {_key(n): n.name for n in self.splat_nodes(scene)}
            out = SelectionSummary(total=int(sum(len(v) for v in per.values())),
                                   per_node={names.get(k, k): len(v) for k, v in per.items()})
            src = self._resolve_source(scene, per)
            out.target_name = src.name if src is not None else ""
            return out
        except BridgeError as e:
            return SelectionSummary(error=str(e))
        except Exception as e:                     # noqa: BLE001 - never break the panel's draw
            return SelectionSummary(error="%s: %s" % (type(e).__name__, e))

    # -- families: a source node and the patch nodes made for it ----------
    def _source_of(self, scene, node):
        """The original node a patch node belongs to (the node itself otherwise)."""
        src_key = _PATCH_SOURCE.get(_key(node))
        if src_key:
            src = _node_by_key(scene, src_key)
            if src is not None:
                return src
        if PATCH_TAG in node.name:
            base = node.name.split(PATCH_TAG)[0]
            src = scene.get_node(base)
            if src is not None and _is_splat(src):
                return src
        return node

    def _family(self, scene, source) -> list:
        """``source`` followed by its patch nodes that share its parent, in scene order."""
        fam = [source]
        prefix = source.name + PATCH_TAG
        for n in self.splat_nodes(scene):
            if n.id == source.id:
                continue
            mine = _PATCH_SOURCE.get(_key(n)) == _key(source) or n.name.startswith(prefix)
            if mine and n.parent_id == source.parent_id and n.gaussian_count > 0:
                fam.append(n)
        return fam

    def _resolve_source(self, scene, per: dict):
        nodes = {(_key(n)): n for n in self.splat_nodes(scene)}
        if per:
            # the node holding most of the selection (patch nodes count for their source)
            score: dict = {}
            for k, v in per.items():
                n = nodes.get(k)
                if n is None:
                    continue
                src = self._source_of(scene, n)
                score[_key(src)] = score.get(_key(src), 0) + len(v)
            if score:
                return nodes.get(max(score, key=score.get)) or _node_by_key(scene, max(score, key=score.get))
        name = lf.get_selected_node_name() if lf.has_selection() else ""
        if name:
            n = scene.get_node(name)
            if n is not None and _is_splat(n):
                return self._source_of(scene, n)
        vis = [n for n in self.splat_nodes(scene) if n.visible]
        return self._source_of(scene, vis[0]) if vis else None

    # -- camera -----------------------------------------------------------
    def camera_for(self, node_world) -> Optional[convert.LocalCamera]:
        view = lf.get_current_view()
        if view is None:
            return None
        R = _np(view.rotation).reshape(3, 3)
        T = _np(view.translation).reshape(3)
        return convert.camera_to_local(R, T, node_world, float(view.fov_y),
                                       int(view.width), int(view.height))

    # -- snapshot (UI thread) --------------------------------------------
    def snapshot(self, need_selection: bool = True, context: float = 4.5,
                 crop: bool = True) -> Snapshot:
        """Copy what the engine needs, cropped to the neighbourhood of the selection.

        splatcore only ever looks a few hole-widths around the stroke
        (``RepairParams.neighbourhood`` = 3 half-widths of donor reach), but it
        builds k-d trees and copies over *every* live splat it is given. On a
        3M-splat scene that is most of the cost -- and copying all SH
        coefficients alone is ~0.5 GB on the UI thread. So positions are read
        first, the live splats inside the selection's box grown by ``context``
        x its half-size are kept, and only those rows are gathered.
        Workspace index -> node index goes through ``PartMeta.rows``.
        """
        scene = _scene()
        per = self.selection_per_node(scene)
        source = self._resolve_source(scene, per)
        if source is None:
            raise BridgeError("No splat node is available as a repair target.")
        if need_selection and not per:
            raise BridgeError("Select the splats to repair first (any LichtFeld selection tool).")
        family = self._family(scene, source)
        src_world = convert.as_matrix4(source.world_transform)
        src_local = convert.as_matrix4(source.local_transform)
        src_inv = np.linalg.inv(src_world)

        # Pass 1: positions, soft-delete mask and selection of every family node.
        nodes = []
        for node in family:
            sd = node.splat_data()
            if sd is None:
                continue
            means = _np(sd.means_raw).reshape(-1, 3).astype(np.float32, copy=False)
            n = means.shape[0]
            dead = _np(sd.deleted).astype(bool).ravel() if sd.has_deleted_mask() else np.zeros(n, bool)
            if dead.shape[0] != n:
                dead = np.zeros(n, bool)
            M = src_inv @ convert.as_matrix4(node.world_transform)
            moved = not np.allclose(M, np.eye(4), atol=1e-6)
            pos = (means.astype(np.float64) @ M[:3, :3].T + M[:3, 3]) if moved else means
            sel = per.get(_key(node), np.zeros(0, np.int64))
            sel = sel[(sel >= 0) & (sel < n)]
            sel = sel[~dead[sel]]
            nodes.append((node, sd, pos, dead, sel, M if moved else None))
        if not nodes:
            raise BridgeError("The target node has no splat data.")
        sel_pts = np.concatenate([p[s] for _, _, p, _, s, _ in nodes]).astype(np.float64)
        if need_selection and not len(sel_pts):
            raise BridgeError("The selection is not on %r (or its repair patches), "
                              "or only covers deleted splats." % source.name)

        # The crop box: selection AABB grown by context x half-size.
        boxes = []
        if len(sel_pts):
            lo, hi = sel_pts.min(0), sel_pts.max(0)
            half = max(float(np.max(hi - lo)) * 0.5, 1e-6)
            boxes.append((lo - context * half, hi + context * half))
        lo = np.min([b[0] for b in boxes], axis=0) if boxes else None
        hi = np.max([b[1] for b in boxes], axis=0) if boxes else None

        # Pass 2: gather only the rows inside the box.
        sets, parts, ws_parts, sel_ws, at, k_max = [], [], [], [], 0, 0
        total_live = 0
        for node, sd, pos, dead, sel, M in nodes:
            keep = ~dead
            total_live += int(keep.sum())
            if crop and lo is not None:
                keep &= np.all((pos >= lo) & (pos <= hi), axis=1)
            keep[sel] = True                      # selected splats always come along
            rows = np.flatnonzero(keep).astype(np.int64)
            s = self._gather(sd, rows)
            if M is not None:
                s = convert.transform_splats(s, M)
            k_max = max(k_max, s.f_rest.shape[1])
            sets.append(s)
            parts.append(PartMeta(_key(node), node.name, int(pos.shape[0]), rows))
            ws_parts.append((_key(node), at, len(rows)))
            sel_ws.append(np.searchsorted(rows, sel) + at)
            at += len(rows)
        sets = [convert.pad_sh(s, k_max) for s in sets]
        splats = sets[0]
        for s in sets[1:]:
            splats = splats.concat(s)
        ws = Workspace(splats=splats, alive=np.ones(splats.n, bool), parts=ws_parts)
        selected = np.unique(np.concatenate(sel_ws)) if sel_ws else np.zeros(0, np.int64)

        sd0 = family[0].splat_data()
        try:
            cam = self.camera_for(src_world)
        except Exception:                          # noqa: BLE001 - camera is optional
            cam = None
        return Snapshot(
            workspace=ws, parts=parts, source_key=_key(source), source_name=source.name,
            source_parent=int(source.parent_id), source_local=src_local, source_world=src_world,
            sh_degree=int({0: 0, 3: 1, 8: 2, 15: 3}.get(k_max, 0)), selected=selected,
            camera=cam, scene_scale=float(getattr(sd0, "scene_scale", 1.0) or 1.0),
            info={"nodes": [p.name for p in parts], "workspace": int(ws.n), "live": total_live,
                  "selectedOutside": int(sum(len(v) for v in per.values()) - len(selected))})

    @staticmethod
    def _gather(sd, rows: np.ndarray) -> SplatSet:
        """The attribute rows ``rows`` of one node as a SplatSet, without copying the rest.

        Gathers on the GPU with ``Tensor.index_select`` (releases the GIL) and
        reads SH-rest with ``SplatData.shN_rows`` (copies only those rows,
        no full decode of the swizzled SH storage). Falls back to full copies
        on builds without them.
        """
        idx_cpu = lf.Tensor.from_numpy(np.ascontiguousarray(rows, np.int64))

        def take(t):
            try:
                ix = idx_cpu.cuda() if getattr(t, "is_cuda", False) else idx_cpu
                return _np(t.index_select(0, ix))
            except Exception:                      # noqa: BLE001
                return _np(t)[rows]
        means, sh0 = take(sd.means_raw), take(sd.sh0_raw)
        scaling, rotation, opacity = take(sd.scaling_raw), take(sd.rotation_raw), take(sd.opacity_raw)
        shN = None
        degree = int(getattr(sd, "max_sh_degree", 0) or 0)
        try:
            shN = _np(sd.shN_rows(idx_cpu, degree))
        except Exception:                          # noqa: BLE001
            shN = None
        if shN is None or shN.shape[0] != len(rows):
            shN = _np(sd.shN_raw)[rows]
        return convert.splatset_from_arrays(means, sh0, shN, scaling, rotation, opacity)

    # -- viewport picture (UI thread) ------------------------------------
    def render_view_u8(self, max_size: int = 1536) -> tuple:
        """The current viewport as uint8 RGB (H, W, 3) + the camera it was taken from.

        Uses ``render_lightfield_view_u8`` (shift 0 = an ordinary perspective
        camera) because it hides selection highlights without clearing the
        selection; falls back to ``render_view_u8``. Both take the vertical FOV.
        """
        view = lf.get_current_view()
        if view is None:
            raise BridgeError("No viewport camera is available.")
        W, H = int(view.width), int(view.height)
        k = min(1.0, float(max_size) / max(W, H, 1))
        w, h = max(int(W * k) // 8 * 8, 64), max(int(H * k) // 8 * 8, 64)
        img = None
        fn = getattr(lf, "render_lightfield_view_u8", None)
        if fn is not None:
            try:
                img = fn(view.rotation, view.translation, w, h, float(view.fov_y), 0.0)
            except Exception:                      # noqa: BLE001
                img = None
        if img is None:
            img = lf.render_view_u8(view.rotation, view.translation, w, h, float(view.fov_y))
        if img is None:
            raise BridgeError("The viewport could not be rendered.")
        a = _np(img)
        if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[-1] not in (3, 4):
            a = np.transpose(a, (1, 2, 0))
        return np.ascontiguousarray(a[..., :3]).astype(np.uint8), (w, h)

    # -- apply (UI thread) -----------------------------------------------
    def apply(self, snap: Snapshot, result: EditResult, label: str) -> dict:
        """Fold ``result`` into the scene as one undo step. Returns a report."""
        scene = _scene()
        # 1. The scene must still be the one the edit was computed on.
        for p in snap.parts:
            n = _node_by_key(scene, p.key)
            if n is None:
                raise BridgeError("%r was removed while the repair ran; nothing was changed." % p.name)
            if int(n.gaussian_count) != p.count:
                raise BridgeError("%r changed while the repair ran; nothing was changed." % p.name)
        removed = snap.workspace.split(result.removed)
        added = result.added
        if not removed and added.n == 0:
            return {"removed": 0, "added": 0, "node": None}

        patch_name = None
        if added.n:
            patch_name = "%s%s %d" % (snap.source_name, PATCH_TAG, next(_patch_counter))
            while scene.get_node(patch_name) is not None:
                patch_name = "%s%s %d" % (snap.source_name, PATCH_TAG, next(_patch_counter))

        masks = {}
        rows_of = {p.key: p.rows for p in snap.parts}
        for key, local in removed.items():
            n = _node_by_key(scene, key)
            m = np.zeros(int(n.gaussian_count), bool)
            rows = rows_of.get(key)
            m[rows[local] if rows is not None else local] = True
            masks[key] = m

        def do_delete():
            sc = _scene()
            for key, m in masks.items():
                node = _node_by_key(sc, key)
                sd = node.splat_data() if node is not None else None
                if sd is not None and int(node.gaussian_count) == m.shape[0]:
                    sd.soft_delete(_tensor(m))
            sc.notify_changed()

        def undo_delete():
            sc = _scene()
            for key, m in masks.items():
                node = _node_by_key(sc, key)
                sd = node.splat_data() if node is not None else None
                if sd is not None and int(node.gaussian_count) == m.shape[0]:
                    sd.undelete(_tensor(m))
            sc.notify_changed()

        report = {"removed": int(sum(int(m.sum()) for m in masks.values())),
                  "added": int(added.n), "node": patch_name, "undo": "native"}
        tx_factory = getattr(getattr(lf, "undo", None), "transaction", None)
        if tx_factory is None:
            # No grouped history in this build: apply directly and let the
            # panel's own history (history.py) offer the revert.
            self._add_patch(scene, snap, added, patch_name)
            do_delete()
            report["undo"] = "plugin"
            report["revert"] = lambda: (undo_delete(), patch_name and _remove_node(patch_name))
            return report
        with tx_factory(label) as tx:
            self._add_patch(scene, snap, added, patch_name)
            if masks:
                tx.add(undo_delete, do_delete)      # runs do_delete now
        scene.notify_changed()
        return report

    def _add_patch(self, scene, snap: Snapshot, added: SplatSet, name: Optional[str]):
        if not added.n or name is None:
            return
        a = convert.arrays_from_splatset(added)
        node_id = scene.add_splat(
            name, _tensor(a["means"]), _tensor(a["sh0"]), _tensor(a["shN"]),
            _tensor(a["scaling"]), _tensor(a["rotation"]), _tensor(a["opacity"]),
            sh_degree=a["sh_degree"], scene_scale=snap.scene_scale,
            parent=snap.source_parent)
        node = scene.get_node_by_id(node_id) if node_id is not None and node_id >= 0 else None
        if node is None:
            node = scene.get_node(name)
        if node is None:
            raise BridgeError("LichtFeld refused the new splat node.")
        # Same parent + same local transform = same frame as the source.
        if not np.allclose(snap.source_local, np.eye(4), atol=1e-9):
            scene.set_node_transform(node.name, snap.source_local.astype(np.float32))
        with _LOCK:
            _PATCH_SOURCE[_key(node)] = snap.source_key


def _remove_node(name: str):
    try:
        _scene().remove_node(name, keep_children=False)
    except Exception:                              # noqa: BLE001
        pass


def schedule_ui(fn: Callable[[], None]):
    """Run ``fn`` on LichtFeld's UI thread (directly if no scheduler exists)."""
    sched = getattr(getattr(lf, "ui", None), "schedule_on_ui_thread", None)
    if sched is None:
        fn()
    else:
        sched(fn)
    redraw = getattr(getattr(lf, "ui", None), "request_redraw", None)
    if redraw is not None:
        try:
            redraw()
        except Exception:                          # noqa: BLE001
            pass
