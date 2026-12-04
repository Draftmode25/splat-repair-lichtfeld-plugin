"""Conversion between LichtFeld layouts/coordinates and splatcore. Run: python tests/test_convert.py"""
import numpy as np

from _common import surface, run_all
from splat_repair.engine import Workspace
from splat_repair.engine import convert as cv


def _lf_arrays(s):
    """What LichtFeld's SplatData hands out, as NumPy: sh0 [N,1,3], opacity [N,1]."""
    return (s.xyz, s.f_dc[:, None, :], s.f_rest, s.scale, s.rot, s.opacity[:, None])


def test_roundtrip_is_exact():
    s = surface(500)
    back = cv.splatset_from_arrays(*_lf_arrays(s))
    for a in ("xyz", "f_dc", "f_rest", "opacity", "scale", "rot"):
        assert np.array_equal(getattr(back, a), getattr(s, a)), a
    arr = cv.arrays_from_splatset(back)
    assert arr["sh0"].shape == (500, 1, 3) and arr["opacity"].shape == (500, 1)
    assert arr["shN"].shape == (500, 15, 3) and arr["sh_degree"] == 3
    assert np.allclose(np.linalg.norm(arr["rotation"], axis=1), 1.0, atol=1e-6)


def test_degree_zero_and_bad_sh():
    s = surface(50, sh=0)
    got = cv.splatset_from_arrays(s.xyz, s.f_dc[:, None], np.zeros((50, 0, 3)), s.scale, s.rot,
                                  s.opacity[:, None])
    assert got.sh_degree == 0
    try:
        cv.splatset_from_arrays(s.xyz, s.f_dc, np.zeros((50, 5, 3)), s.scale, s.rot, s.opacity)
    except ValueError:
        pass
    else:
        raise AssertionError("5 SH coefficients must be refused")


def test_pad_sh():
    s = surface(20, sh=3)
    p = cv.pad_sh(s, 15)
    assert p.f_rest.shape == (20, 15, 3) and np.array_equal(p.f_rest[:, :3], s.f_rest)
    assert not p.f_rest[:, 3:].any()


def test_selection_slices_follow_scene_order():
    sl = cv.selection_slices([("a", 3), ("b", 0), ("c", 4)])
    mask = np.array([0, 2, 0, 1, 0, 0, 1], np.uint8)      # group ids, not bools
    per = cv.selected_per_node(mask, sl)
    assert list(per) == ["a", "c"]
    assert per["a"].tolist() == [1] and per["c"].tolist() == [0, 3]
    try:
        cv.selected_per_node(mask[:-1], sl)
    except ValueError:
        pass
    else:
        raise AssertionError("a short mask must be refused")


def test_workspace_indices_and_split():
    s = surface(30)
    ws = Workspace(splats=s, alive=np.ones(30, bool), parts=[("a", 0, 10), ("b", 10, 20)])
    idx = cv.workspace_indices({"a": np.array([1, 9, 99]), "b": np.array([0, 5]), "zz": np.array([1])}, ws)
    assert idx.tolist() == [1, 9, 10, 15]
    sp = ws.split(idx)
    assert sp["a"].tolist() == [1, 9] and sp["b"].tolist() == [0, 5]


def _look(forward_vis, up_vis=(0, 1, 0)):
    """A visualizer camera-to-world rotation (columns right, up, back) like lf.look_at."""
    f = np.asarray(forward_vis, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, up_vis)
    r /= np.linalg.norm(r)
    u = np.cross(-f, r)
    return np.column_stack([r, u, -f])


def test_camera_identity_node_flips_y_and_z():
    # Visualizer camera at (0,0,5) looking down -Z with +Y up ...
    R = _look([0, 0, -1])
    cam = cv.camera_to_local(R, [0, 0, 5], np.eye(4), 50.0, 640, 480)
    # ... is, in data coordinates (Y down, Z flipped), at (0,0,-5) looking down +Z with up -Y.
    assert np.allclose(cam.eye, [0, 0, -5])
    assert np.allclose(cam.forward, [0, 0, 1])
    assert np.allclose(cam.up, [0, -1, 0])
    # The origin projects to the image centre; a point "up" on screen has a smaller row.
    uv, z = cam.project(np.array([[0, 0, 0], [0, -1, 0]], float))
    assert np.allclose(uv[0], [320, 240]) and z[0] > 0
    assert uv[1, 1] < 240


def test_camera_into_a_moved_node():
    W = np.eye(4)
    W[:3, 3] = [10, 0, 0]
    ang = np.radians(90)
    W[:3, :3] = [[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]]
    R = _look([0, 0, -1])
    cam = cv.camera_to_local(R, [10, 0, 5], W, 50.0, 100, 100)
    # data eye (10, 0, -5) -> local: W^-1 => (0, 0, -5); forward stays +Z (rotation about Z).
    assert np.allclose(cam.eye, [0, 0, -5], atol=1e-9)
    assert np.allclose(cam.forward, [0, 0, 1], atol=1e-9)
    # data up (0,-1,0) rotated by -90 deg about Z -> (-1, 0, 0)
    assert np.allclose(cam.up, [-1, 0, 0], atol=1e-9)


def test_hole_mask_covers_projected_selection():
    R = _look([0, 0, -1])
    cam = cv.camera_to_local(R, [0, 0, 5], np.eye(4), 50.0, 320, 240)
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(-0.3, 0.3, 400), rng.uniform(-0.3, 0.3, 400), np.zeros(400)])
    m = cv.hole_mask(cam, pts, np.full((400, 3), 0.02), grow=4)
    assert m.shape == (240, 320)
    assert m[120, 160], "the centre of the selection must be in the mask"
    assert not m[5, 5], "far corners must stay outside"
    frac = m.mean()
    assert 0.005 < frac < 0.3, frac


def test_transform_splats_moves_positions_and_quats():
    s = surface(100)
    M = np.eye(4)
    ang = np.radians(30)
    M[:3, :3] = 2.0 * np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    M[:3, 3] = [1, 2, 3]
    t = cv.transform_splats(s, M)
    want = s.xyz.astype(np.float64) @ M[:3, :3].T + M[:3, 3]
    assert np.allclose(t.xyz, want, atol=1e-4)
    assert np.allclose(t.scale, s.scale + np.log(2.0), atol=1e-5)
    assert not np.allclose(t.rot, s.rot)
    assert cv.transform_splats(s, np.eye(4)) is s


if __name__ == "__main__":
    run_all(globals())
