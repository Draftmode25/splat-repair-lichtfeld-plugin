"""Data and coordinate conversion between LichtFeld Studio and splatcore. Pure NumPy.

Everything LichtFeld-specific that can be expressed without importing
``lichtfeld`` lives here, so it is unit-tested outside the app
(``tests/test_convert.py``).

Attribute layout (verified against LichtFeld ``src/python/stubs/lichtfeld/scene.pyi``
and splat-repair ``core/splatcore/io.py``):

=================  ==========================  ==============================
quantity           LichtFeld ``SplatData``     splatcore ``SplatSet``
=================  ==========================  ==============================
position           ``means_raw``   [N,3]       ``xyz``     [N,3]
SH DC              ``sh0_raw``     [N,1,3]     ``f_dc``    [N,3]
SH rest            ``shN_raw``     [N,K,3]     ``f_rest``  [N,K,3]
opacity (logit)    ``opacity_raw`` [N,1]       ``opacity`` [N]
scale (log)        ``scaling_raw`` [N,3]       ``scale``   [N,3]
rotation (wxyz)    ``rotation_raw``[N,4]       ``rot``     [N,4]
soft delete        ``deleted``     [N] bool    ``~alive``
=================  ==========================  ==============================

``shN_raw`` is materialised by LichtFeld in canonical ``[N, (deg+1)^2-1, 3]``
layout: coefficient-major with the colour channel last -- the same layout as
splatcore's in-memory ``f_rest`` (``io.py``: "(N, K, 3) SH bands 1..,
coeff-major, channel last"). PLY files store it channel-major; both sides
convert on file I/O, so no transpose is needed in memory.

Coordinates (LichtFeld ``src/rendering/include/rendering/coordinate_conventions.hpp``):

* Raw model data (``means_raw``) is in *data* coordinates -- the PLY/COLMAP
  frame, +Y down. That is also splatcore's frame (``document.DEFAULT_UP`` is
  ``(0, -1, 0)``), so splats go across untouched.
* Viewport cameras (``lf.get_current_view()``) are in *visualizer* world
  coordinates. Visualizer world = ``diag(1, -1, -1)`` x data world.
* ``ViewInfo.rotation`` is the visualizer camera-to-world rotation, row-major,
  columns = (right, up, back); forward is ``-column 2``. ``ViewInfo.translation``
  is the eye position (``lf.get_camera()`` builds ``eye``/``up`` from the very
  same fields; ``lf.look_at`` returns this convention).
* A node's ``world_transform`` is a row-major 4x4 tuple mapping node-local
  data coordinates to data world. **Assumption**: it is the data-world
  transform (LichtFeld applies the visualizer basis change "once at the
  visualizer boundary"), not the visualizer one. If a future build changes
  that, only :data:`DATA_TO_VIS` handling in :func:`camera_to_local` moves.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

from . import SplatSet, Workspace

# Visualizer <-> data world basis change: a flip of Y and Z (its own inverse).
DATA_TO_VIS = np.diag([1.0, -1.0, -1.0])
VIS_TO_DATA = DATA_TO_VIS


# ------------------------------------------------------------------ splats
def splatset_from_arrays(means, sh0, shN, scaling, rotation, opacity) -> SplatSet:
    """LichtFeld raw attribute arrays (NumPy) -> splatcore ``SplatSet``.

    Accepts the shapes LichtFeld hands out (``sh0`` [N,1,3], ``opacity`` [N,1])
    as well as already-squeezed ones. ``shN`` may be None or have K = 0
    (SH degree 0).
    """
    xyz = _f32(means).reshape(-1, 3)
    n = xyz.shape[0]
    f_dc = _f32(sh0).reshape(n, 3)
    if shN is None:
        f_rest = np.zeros((n, 0, 3), np.float32)
    else:
        f_rest = _f32(shN)
        if f_rest.size == 0:
            f_rest = np.zeros((n, 0, 3), np.float32)
        f_rest = f_rest.reshape(n, -1, 3)
    if f_rest.shape[1] not in (0, 3, 8, 15):
        raise ValueError("%d SH-rest coefficients per channel match no SH degree 0-3"
                         % f_rest.shape[1])
    return SplatSet(
        xyz=xyz,
        f_dc=f_dc,
        f_rest=f_rest,
        opacity=_f32(opacity).reshape(n),
        scale=_f32(scaling).reshape(n, 3),
        rot=_f32(rotation).reshape(n, 4),
    )


def arrays_from_splatset(s: SplatSet) -> dict:
    """splatcore ``SplatSet`` -> the arrays ``Scene.add_splat`` takes (NumPy, float32).

    Keys match ``add_splat``'s keyword names: ``means``, ``sh0`` [N,1,3],
    ``shN`` [N,K,3], ``scaling`` (log), ``rotation`` (wxyz, normalised),
    ``opacity`` [N,1] (logit), plus ``sh_degree``.
    """
    n = s.n
    rot = np.asarray(s.rot, np.float64)
    norm = np.linalg.norm(rot, axis=1, keepdims=True)
    rot = np.where(norm > 1e-12, rot / np.maximum(norm, 1e-12), np.array([[1.0, 0, 0, 0]]))
    return {
        "means": np.ascontiguousarray(s.xyz, np.float32).reshape(n, 3),
        "sh0": np.ascontiguousarray(s.f_dc, np.float32).reshape(n, 1, 3),
        "shN": np.ascontiguousarray(s.f_rest, np.float32).reshape(n, -1, 3),
        "scaling": np.ascontiguousarray(s.scale, np.float32).reshape(n, 3),
        "rotation": np.ascontiguousarray(rot, np.float32),
        "opacity": np.ascontiguousarray(s.opacity, np.float32).reshape(n, 1),
        "sh_degree": int(s.sh_degree),
    }


def pad_sh(s: SplatSet, k: int) -> SplatSet:
    """``s`` with exactly ``k`` SH-rest coefficients per channel (zero-padded or cut).

    Needed when a workspace joins nodes of different SH degree: splatcore's
    ``concat`` refuses mixed degrees.
    """
    have = s.f_rest.shape[1]
    if have == k:
        return s
    if have > k:
        rest = s.f_rest[:, :k, :]
    else:
        rest = np.concatenate([s.f_rest, np.zeros((s.n, k - have, 3), np.float32)], axis=1)
    return SplatSet(xyz=s.xyz, f_dc=s.f_dc, f_rest=np.ascontiguousarray(rest, np.float32),
                    opacity=s.opacity, scale=s.scale, rot=s.rot, extra=dict(s.extra))


def transform_splats(s: SplatSet, M: np.ndarray) -> SplatSet:
    """``s`` moved by the 4x4 similarity ``M`` (rotation x uniform scale + translation).

    Used to bring a sibling node into the workspace frame when its transform
    differs. Positions, log-scales and quaternions follow; SH bands 1..3 are
    rotated with splatcore's own SH rotation (``shtools``) so view-dependent
    colour stays attached to the surface.
    """
    M = np.asarray(M, np.float64).reshape(4, 4)
    if np.allclose(M, np.eye(4), atol=1e-9):
        return s
    from splatcore import transform as xf
    A = M[:3, :3]
    sc = float(np.cbrt(abs(np.linalg.det(A))))
    if sc < 1e-12:
        raise ValueError("the node transform is degenerate")
    R = A / sc
    if np.linalg.det(R) < 0:
        raise ValueError("mirrored node transforms are not supported")
    out = s.take(np.arange(s.n))
    out.xyz = out.xyz.copy()
    out.scale = out.scale.copy()
    out.rot = out.rot.copy()
    out.f_rest = out.f_rest.copy()
    q = _quat_from_matrix(R)
    xf.apply(out, np.arange(out.n), q.tolist(), M[:3, 3].tolist(), sc, [0.0, 0.0, 0.0])
    return out


def _quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a rotation matrix."""
    R = np.asarray(R, np.float64)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        v = np.zeros(3)
        v[i] = 0.25 * s
        v[j] = (R[j, i] + R[i, j]) / s
        v[k] = (R[k, i] + R[i, k]) / s
        q = [(R[k, j] - R[j, k]) / s, *v]
    q = np.asarray(q, np.float64)
    return q / np.linalg.norm(q)


# --------------------------------------------------------------- selection
@dataclass
class NodeSlice:
    """Where one splat node's gaussians sit in LichtFeld's global selection mask."""

    key: str        # node uuid (or name) -- whatever the caller identifies nodes by
    start: int
    count: int


def selection_slices(nodes: Iterable[tuple]) -> list:
    """``[(key, gaussian_count), ...]`` in scene order -> :class:`NodeSlice` list.

    LichtFeld's Gaussian selection mask (``Scene.selection_mask``) spans *every*
    splat node -- visible or not -- laid end to end in the scene's internal
    node order (``core/scene.cpp``: ``currentSelectionCapacity`` =
    ``getSelectionGaussianCount`` and ``selectionMaskSliceForNode``, which walk
    ``nodes_`` and add each SPLAT node's ``gaussian_count``). ``Scene.get_nodes()``
    walks the same ``nodes_`` vector, so feeding its SPLAT nodes in order gives
    the right offsets. The bridge checks the total against the mask length.
    """
    out, at = [], 0
    for key, count in nodes:
        count = int(count)
        out.append(NodeSlice(str(key), at, count))
        at += count
    return out


def selected_per_node(mask, slices: Sequence[NodeSlice]) -> dict:
    """Global uint8/bool selection mask -> ``{key: node-local indices}`` (non-empty only).

    LichtFeld stores the selection *group id* per gaussian (uint8, 0 = not
    selected), so anything non-zero counts.
    """
    m = np.asarray(mask).ravel()
    total = sum(s.count for s in slices)
    if m.shape[0] != total:
        raise ValueError("the selection mask has %d entries, the splat nodes %d"
                         % (m.shape[0], total))
    out = {}
    for s in slices:
        local = np.flatnonzero(m[s.start:s.start + s.count])
        if len(local):
            out[s.key] = local.astype(np.int64)
    return out


def workspace_indices(per_node: dict, ws: Workspace) -> np.ndarray:
    """``{key: node-local indices}`` -> workspace indices (for the nodes in the workspace)."""
    got = []
    for key, start, count in ws.parts:
        local = per_node.get(key)
        if local is None:
            continue
        local = np.asarray(local, np.int64)
        local = local[(local >= 0) & (local < count)]
        got.append(local + start)
    return np.unique(np.concatenate(got)) if got else np.zeros(0, np.int64)


# ------------------------------------------------------------------ camera
def as_matrix4(t) -> np.ndarray:
    """A LichtFeld 4x4 (tuple of 4 row tuples, or 16 row-major floats) -> ndarray."""
    a = np.asarray(t, np.float64)
    if a.size != 16:
        raise ValueError("expected a 4x4 transform, got %d numbers" % a.size)
    return a.reshape(4, 4)


@dataclass
class LocalCamera:
    """A viewport camera expressed in a node's local (data) frame."""

    eye: np.ndarray        # camera position
    forward: np.ndarray    # unit viewing direction
    up: np.ndarray         # unit "screen up" direction
    right: np.ndarray      # unit "screen right" direction
    fov_y: float           # vertical field of view, degrees
    width: int
    height: int

    def target(self, distance: float = 1.0) -> np.ndarray:
        return self.eye + self.forward * float(distance)

    def view_matrix_cv(self) -> np.ndarray:
        """World(local)-to-camera, OpenCV convention (+X right, +Y down, +Z forward).

        The same convention as splatcore's ``gpu.look_at_camera``.
        """
        R = np.stack([self.right, -self.up, self.forward])
        V = np.eye(4)
        V[:3, :3] = R
        V[:3, 3] = -R @ self.eye
        return V

    def focal_px(self) -> float:
        return 0.5 * self.height / np.tan(np.radians(self.fov_y) * 0.5)

    def project(self, points: np.ndarray) -> tuple:
        """Local points -> (pixel xy [N,2], camera depth [N]). Pixel (0,0) = top-left."""
        V = self.view_matrix_cv()
        p = np.asarray(points, np.float64).reshape(-1, 3)
        c = p @ V[:3, :3].T + V[:3, 3]
        z = c[:, 2]
        f = self.focal_px()
        with np.errstate(divide="ignore", invalid="ignore"):
            x = f * c[:, 0] / z + self.width * 0.5
            y = f * c[:, 1] / z + self.height * 0.5
        return np.column_stack([x, y]), z


def camera_to_local(rotation_vis, eye_vis, node_world, fov_y: float,
                    width: int, height: int) -> LocalCamera:
    """``lf.get_current_view()`` fields + a node's ``world_transform`` -> :class:`LocalCamera`.

    ``rotation_vis``: 3x3 row-major visualizer camera-to-world (columns right,
    up, back). ``eye_vis``: eye in visualizer world. ``node_world``: the node's
    row-major 4x4 data-world transform.
    """
    R = np.asarray(rotation_vis, np.float64).reshape(3, 3)
    eye = np.asarray(eye_vis, np.float64).reshape(3)
    W = as_matrix4(node_world)
    A = W[:3, :3]
    if abs(np.linalg.det(A)) < 1e-18:
        raise ValueError("the node transform is degenerate")
    A_inv = np.linalg.inv(A)

    def point(pv):
        pd = VIS_TO_DATA @ pv                     # visualizer world -> data world
        return A_inv @ (pd - W[:3, 3])            # data world -> node local

    def direction(dv):
        dd = A_inv @ (VIS_TO_DATA @ dv)
        n = np.linalg.norm(dd)
        return dd / n if n > 1e-12 else dd

    right = direction(R[:, 0])
    up = direction(R[:, 1])
    forward = direction(-R[:, 2])
    return LocalCamera(eye=point(eye), forward=forward, up=up, right=right,
                       fov_y=float(fov_y), width=int(width), height=int(height))


# ------------------------------------------------------------- hole masks
def hole_mask(cam: LocalCamera, xyz, sigma=None, grow: int = 6, min_radius: float = 1.5,
              sigma_k: float = 2.0) -> np.ndarray:
    """Rasterise the selected splats into a viewport-sized hole mask (H, W) bool.

    Each centre becomes a disc of ``sigma_k`` x its largest world-space sigma,
    projected (at least ``min_radius`` px), and the mask is grown by ``grow``
    pixels -- splatcore's ``DeepParams.mask_grow`` default is 6 -- so the
    inpainter also replaces the soft fringe of the defect.
    """
    from scipy import ndimage
    H, W = int(cam.height), int(cam.width)
    mask = np.zeros((H, W), bool)
    p = np.asarray(xyz, np.float64).reshape(-1, 3)
    if not len(p):
        return mask
    uv, z = cam.project(p)
    ok = np.isfinite(uv).all(1) & (z > 1e-6)
    if sigma is None:
        r = np.full(len(p), min_radius)
    else:
        sg = np.asarray(sigma, np.float64).reshape(len(p), -1).max(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.maximum(sigma_k * sg * cam.focal_px() / np.where(z > 1e-6, z, np.inf), min_radius)
    uv, r = uv[ok], np.minimum(r[ok], max(H, W) * 0.25)
    inside = (uv[:, 0] > -r) & (uv[:, 0] < W + r) & (uv[:, 1] > -r) & (uv[:, 1] < H + r)
    uv, r = uv[inside], r[inside]
    # Splat discs on a grid, bucketed by radius so large discs do not cost a
    # per-pixel loop: stamp the centre pixels, then dilate once per bucket.
    for lo, hi in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 1e9)):
        sel = (r >= lo) & (r < hi)
        if not sel.any():
            continue
        seed = np.zeros((H, W), bool)
        xi = np.clip(np.round(uv[sel, 0]).astype(np.int64), 0, W - 1)
        yi = np.clip(np.round(uv[sel, 1]).astype(np.int64), 0, H - 1)
        seed[yi, xi] = True
        rad = int(np.ceil(min(np.median(r[sel]), hi if hi < 1e9 else np.max(r[sel]))))
        mask |= ndimage.binary_dilation(seed, structure=_disc(rad)) if rad > 0 else seed
    # Close the gaps between neighbouring discs, then grow.
    mask = ndimage.binary_closing(mask, structure=_disc(3), iterations=1)
    mask = ndimage.binary_fill_holes(mask)
    if grow > 0:
        mask = ndimage.binary_dilation(mask, structure=_disc(int(grow)))
    return mask


def _disc(r: int) -> np.ndarray:
    r = max(int(r), 0)
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def _f32(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a), dtype=np.float32)
