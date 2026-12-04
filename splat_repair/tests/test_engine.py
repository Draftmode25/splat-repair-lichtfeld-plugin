"""The engine adapter on synthetic surfaces (CPU paths only). Run: python tests/test_engine.py"""
import numpy as np

from _common import surface, run_all
from splat_repair import engine
from splat_repair.engine import Workspace

VIEW = [0.0, 0.0, -1.0]          # camera above the z = 0 plane, looking down -z


def _hole(s, r=0.8):
    return np.flatnonzero(np.hypot(s.xyz[:, 0], s.xyz[:, 1]) < r)


def test_fast_fill_copy_engine_fills_on_the_surface():
    s = surface(20000)
    ws = Workspace(splats=s, alive=np.ones(s.n, bool))
    sel = _hole(s)
    res = engine.fast_fill(ws, sel, VIEW, {"seed": 1}, engine="copy", objects=False)
    assert res.kind == "repair", res.kind
    assert res.n_added > 0, "nothing added"
    # The selection goes (plus perhaps a seam ring / haze), nothing far away does.
    assert np.isin(sel, res.removed).mean() > 0.9
    far = np.hypot(s.xyz[res.removed, 0], s.xyz[res.removed, 1]) > 2.5
    assert not far.any(), "removed splats far from the hole"
    # New splats lie on the plane, inside the neighbourhood of the hole.
    face = np.abs(res.added.xyz[:, 2]) < 0.15
    assert face.mean() > 0.5, face.mean()
    assert np.hypot(res.added.xyz[:, 0], res.added.xyz[:, 1]).max() < 3.0
    # SH degree and attribute layout survive.
    assert res.added.f_rest.shape[1:] == (15, 3)
    assert np.isfinite(res.added.xyz).all() and np.isfinite(res.added.f_rest).all()


def test_dead_splats_are_never_touched():
    s = surface(12000, seed=2)
    alive = np.ones(s.n, bool)
    dead = np.flatnonzero(s.xyz[:, 0] > 3.5)
    alive[dead] = False
    ws = Workspace(splats=s, alive=alive)
    res = engine.fast_fill(ws, _hole(s), VIEW, {}, engine="copy", objects=False)
    assert not np.isin(res.removed, dead).any(), "a soft-deleted splat was removed again"
    # A dead splat in the selection is ignored, not an error.
    res2 = engine.fast_fill(ws, np.concatenate([_hole(s), dead[:10]]), VIEW, {}, engine="copy",
                            objects=False)
    assert not np.isin(res2.removed, dead).any()


def test_parts_map_back_to_nodes():
    a, b = surface(8000, seed=3), surface(4000, seed=4)
    s = a.concat(b)
    ws = Workspace(splats=s, alive=np.ones(s.n, bool), parts=[("src", 0, a.n), ("patch", a.n, b.n)])
    res = engine.fast_fill(ws, _hole(s), VIEW, {}, engine="copy", objects=False)
    sp = ws.split(res.removed)
    assert set(sp) <= {"src", "patch"} and len(sp) == 2, sp.keys()
    assert sp["src"].max() < a.n and sp["patch"].max() < b.n


def test_volume_from_points_is_splatcore_wire_format():
    from splatcore.repair import as_volume
    pts = np.random.default_rng(0).uniform(-1, 1, (1000, 3))
    v = engine.volume_from_points(pts, 0.2, [0, 0, 1], max_dabs=50)
    assert len(v["capsules"]) == 50 and len(v["capsules"][0]) == 12
    vol = as_volume(v)
    inside = vol.inside(np.array([v["capsules"][0][:3], [9.0, 9.0, 9.0]]))
    assert inside[0] and not inside[1]
    assert engine.volume_from_points(np.zeros((0, 3)), 0.2, [0, 0, 1]) is None


def test_unknown_params_are_ignored():
    p = engine.make_params(engine.RepairParams, {"density": 2.0, "no_such_knob": 1})
    assert p.density == 2.0


if __name__ == "__main__":
    run_all(globals())
