"""Bridge end to end against the fake ``lichtfeld``: snapshot -> engine -> apply -> undo/redo.

Run: python tests/test_bridge.py
"""
import numpy as np

from _common import surface, run_all
import fake_lf

lf = fake_lf.install()

from splat_repair import bridge as br          # noqa: E402
from splat_repair import engine                 # noqa: E402
from splat_repair.engine import convert as cv   # noqa: E402


def _look_down():
    # Visualizer camera above the scan. Data z = -visualizer z, so a camera at
    # visualizer +z looking down -z looks at the data plane along data +z ...
    # we want the data camera to look along -z (onto z = 0 from +z):
    # data eye (0,0,5) <=> visualizer eye (0,0,-5), forward vis +z.
    f = np.array([0.0, 0.0, 1.0])
    up = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(-f, r)
    return np.column_stack([r, u, -f]), np.array([0.0, 0.0, -5.0])


def _scene(with_other=True):
    sc = fake_lf.Scene()
    lf._state["scene"] = sc
    R, T = _look_down()
    lf._state["view"] = fake_lf.ViewInfo(R, T)
    if with_other:                         # a node before ours: the mask offsets must cope
        o = surface(300, seed=9)
        a = cv.arrays_from_splatset(o)
        sc.add_splat("other", *(lf.Tensor(a[k]) for k in ("means", "sh0", "shN", "scaling", "rotation", "opacity")))
    s = surface(15000, seed=1)
    a = cv.arrays_from_splatset(s)
    sc.add_splat("scan", *(lf.Tensor(a[k]) for k in ("means", "sh0", "shN", "scaling", "rotation", "opacity")),
                 sh_degree=3)
    lf.undo.stack.clear()
    return sc, s


def _select(sc, node_name, local_idx):
    nodes = [n for n in sc.get_nodes() if n.type == fake_lf.NodeType.SPLAT]
    total = sum(n.gaussian_count for n in nodes)
    m = np.zeros(total, np.uint8)
    at = 0
    for n in nodes:
        if n.name == node_name:
            m[at + np.asarray(local_idx)] = 1
        at += n.gaussian_count
    sc.set_selection_mask(m)


def test_camera_is_in_data_frame():
    sc, s = _scene()
    snap = br.SceneBridge().snapshot(need_selection=False)
    assert np.allclose(snap.camera.eye, [0, 0, 5], atol=1e-6)
    assert np.allclose(snap.camera.forward, [0, 0, -1], atol=1e-6)


def test_fast_fill_applies_as_one_undo_step():
    sc, s = _scene()
    hole = np.flatnonzero(np.hypot(s.xyz[:, 0], s.xyz[:, 1]) < 0.7)
    _select(sc, "scan", hole)
    b = br.SceneBridge()
    summ = b.summary()
    assert summ.total == len(hole) and summ.target_name == "scan", summ
    snap = b.snapshot()
    assert snap.source_name == "scan" and len(snap.selected) == len(hole)
    res = engine.fast_fill(snap.workspace, snap.selected, snap.camera.forward, {}, engine="copy",
                           objects=False)
    rep = b.apply(snap, res, "Splat Repair: Fast Fill")
    assert rep["undo"] == "native" and rep["added"] == res.n_added > 0
    scan = sc.get_node("scan")
    patch = sc.get_node(rep["node"])
    assert patch is not None and patch.gaussian_count == res.n_added
    assert patch.parent_id == scan.parent_id
    dead = scan.splat_data().deleted.numpy()
    assert dead.sum() == rep["removed"] and np.isin(hole, np.flatnonzero(dead)).mean() > 0.9
    # The untouched node keeps every splat.
    assert not sc.get_node("other").splat_data().has_deleted_mask()
    # One step in the host's history ...
    assert len(lf.undo.stack) == 1 and lf.undo.stack[0][0] == "Splat Repair: Fast Fill"
    # ... that undoes both halves together ...
    lf.undo.undo()
    assert sc.get_node(rep["node"]) is None
    assert not scan.splat_data().deleted.numpy().any()
    # ... and redoes exactly.
    lf.undo.redo()
    assert sc.get_node(rep["node"]) is not None
    assert scan.splat_data().deleted.numpy().sum() == rep["removed"]


def test_second_fill_sees_the_first_patch():
    sc, s = _scene(with_other=False)
    b = br.SceneBridge()
    hole = np.flatnonzero(np.hypot(s.xyz[:, 0] - 1, s.xyz[:, 1]) < 0.6)
    _select(sc, "scan", hole)
    snap = b.snapshot()
    rep = b.apply(snap, engine.fast_fill(snap.workspace, snap.selected, snap.camera.forward, {},
                                         engine="copy", objects=False), "fill 1")
    # Select splats of the *patch* node: the target resolves to the source,
    # and the workspace is source + patch.
    patch = sc.get_node(rep["node"])
    _select(sc, patch.name, np.arange(min(50, patch.gaussian_count)))
    snap2 = b.snapshot()
    assert snap2.source_name == "scan"
    assert [p.name for p in snap2.parts] == ["scan", patch.name]
    assert len(snap2.selected) == min(50, patch.gaussian_count)
    assert snap2.selected.min() >= snap2.workspace.parts[0][2]      # all in the patch part
    # Splats the first fill deleted are not in the workspace at all.
    dead = sc.get_node("scan").splat_data().deleted.numpy()
    assert dead.sum() == rep["removed"] and not dead[snap2.parts[0].rows].any()


def test_scene_change_during_job_is_refused():
    sc, s = _scene()
    _select(sc, "scan", np.arange(100))
    b = br.SceneBridge()
    snap = b.snapshot()
    res = engine.EditResult("repair", np.arange(10), s.take(np.arange(5)))
    sc.remove_node("scan")
    try:
        b.apply(snap, res, "x")
    except br.BridgeError as e:
        assert "removed" in str(e)
    else:
        raise AssertionError("an edit on a removed node must be refused")


def test_no_selection_is_a_clear_error():
    sc, s = _scene()
    try:
        br.SceneBridge().snapshot()
    except br.BridgeError as e:
        assert "Select" in str(e)
    else:
        raise AssertionError("expected a BridgeError")


def test_progress_stays_with_the_fill_section():
    import time
    from splat_repair.jobs import JobState
    from splat_repair import ui as plugin_ui

    class Layout:
        def __init__(self):
            self.headers = []
            self.progress = []

        def heading(self, *args): pass
        def separator(self): pass
        def bullet_text(self, *args): pass

        def collapsing_header(self, label, default_open=False):
            self.headers.append((label, default_open))
            return True

        def progress_bar(self, value, overlay="", width=0.0, height=0.0):
            self.progress.append((value, overlay))

        def slider_float(self, label, value, lo, hi): return False, value
        def slider_int(self, label, value, lo, hi): return False, value
        def input_float(self, label, value): return False, value
        def combo(self, label, value, items): return False, value
        def checkbox(self, label, value): return False, value
        def slider_float3(self, label, value, lo, hi): return False, value
        def button(self, *args, **kwargs): return False
        def button_styled(self, *args, **kwargs): return False
        def set_tooltip(self, *args): pass
        def text_disabled(self, *args): pass
        def text_colored(self, *args): pass
        def text_wrapped(self, *args): pass
        def label(self, *args): pass
        def same_line(self): pass
        def begin_disabled(self, *args): pass
        def end_disabled(self): pass

    c = plugin_ui.controller()
    c.jobs.state = JobState(name="Deep Fill", stage="inpainting", fraction=0.4,
                            started=time.time(), running=True)
    panel = plugin_ui.SplatRepairPanel()
    deep = Layout()
    panel._draw_deep(deep, c, True)
    assert deep.progress and all(label != "Fast Fill" for label, _ in deep.headers)

    fast = Layout()
    panel._draw_fast(fast, c, True)
    assert not fast.progress
    assert ("Fast Fill", False) in fast.headers

    dependencies = Layout()
    panel._draw_deps(dependencies, c, True)
    assert ("Dependencies", False) in dependencies.headers

    full_panel = Layout()
    panel.draw(full_panel)
    for name in ("Fast Fill", "Deep Fill (LaMa)", "Dependencies", "History"):
        assert any(label == name for label, _ in full_panel.headers), name


def _wait(c, seconds=60):
    import time
    end = time.time() + seconds
    while c.jobs.busy and time.time() < end:
        lf.ui.pump()
        time.sleep(0.02)
    lf.ui.pump()
    assert not c.jobs.busy, "the job never finished"


def test_worker_failure_is_reported_not_stuck():
    from splat_repair.controller import Controller
    c = Controller()

    def boom(progress):
        raise ValueError("engine refused")
    assert c.jobs.start("Fast Fill", boom, lambda r: "applied")
    _wait(c, 10)
    assert c.jobs.state.error == "engine refused", c.jobs.state.error
    assert "ValueError" in c.jobs.state.detail


def test_crop_keeps_only_the_neighbourhood_and_maps_back():
    sc, s = _scene(with_other=False)
    hole = np.flatnonzero(np.hypot(s.xyz[:, 0] - 1, s.xyz[:, 1] + 1) < 0.5)
    _select(sc, "scan", hole)
    b = br.SceneBridge()
    snap = b.snapshot(context=3.0)
    assert snap.workspace.n < s.n * 0.5, snap.workspace.n
    rows = snap.parts[0].rows
    # selected workspace splats are exactly the selected node splats
    assert np.array_equal(rows[snap.selected], np.sort(hole))
    assert np.array_equal(snap.workspace.splats.xyz, s.xyz[rows])
    res = engine.fast_fill(snap.workspace, snap.selected, snap.camera.forward, {}, engine="copy",
                           objects=False)
    rep = b.apply(snap, res, "crop")
    dead = np.flatnonzero(sc.get_node("scan").splat_data().deleted.numpy())
    assert np.array_equal(dead, np.sort(rows[res.removed]))
    lf.undo.undo()
    assert not sc.get_node("scan").splat_data().deleted.numpy().any()


def test_deep_fill_rejection_is_shown_to_user():
    from types import SimpleNamespace
    from splat_repair.controller import Controller
    c = Controller()
    c.bridge.apply = lambda *args: {"removed": 10, "added": 10, "node": "patch",
                                    "undo": "native", "revert": None}
    result = SimpleNamespace(info={"deep": False, "rejected": "no improvement"},
                             kind="repair", seconds=1.0)
    message = c._apply(None, "Deep Fill")(result)
    assert "Deep Fill was not applied" in message, message
    assert "no improvement" in message, message


if __name__ == "__main__":
    run_all(globals())
