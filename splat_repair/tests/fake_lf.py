"""A small stand-in for the ``lichtfeld`` module, for tests outside the app.

It mirrors the behaviour the bridge relies on, as read from LichtFeld's
sources (v0.5.5):

* ``Scene.selection_mask``: uint8 [sum of every SPLAT node's count], in node order.
* ``SplatData``: ``*_raw`` arrays, ``deleted``/``has_deleted_mask``,
  ``soft_delete``/``undelete`` (no history of their own).
* ``Scene.add_splat`` pushes its own undo entry; inside an
  ``lf.undo.transaction`` all entries become one step. ``Transaction.add``
  runs ``redo`` immediately (``py_command.cpp``).
* ``get_current_view``: ``rotation`` row-major visualizer camera-to-world,
  ``translation`` = eye, ``fov_y`` vertical degrees.
"""
from __future__ import annotations

import enum
import sys
import types
import uuid as _uuid

import numpy as np


class Tensor:
    def __init__(self, a):
        self._a = np.asarray(a)
        self.is_cuda = False

    @staticmethod
    def from_numpy(a, copy=True):
        return Tensor(np.array(a, copy=True))

    def cuda(self):
        t = Tensor(self._a)
        t.is_cuda = True
        return t

    def cpu(self):
        return Tensor(self._a)

    def numpy(self, copy=True):
        return np.array(self._a, copy=True)

    @property
    def shape(self):
        return self._a.shape


class NodeType(enum.Enum):
    SPLAT = 0
    GROUP = 2


class SplatData:
    def __init__(self, means, sh0, shN, scaling, rotation, opacity, scene_scale=1.0):
        self.means_raw = Tensor(means)
        self.sh0_raw = Tensor(sh0)
        self.shN_raw = Tensor(shN)
        self.scaling_raw = Tensor(scaling)
        self.rotation_raw = Tensor(rotation)
        self.opacity_raw = Tensor(opacity)
        self._deleted = None
        self.scene_scale = scene_scale

    @property
    def num_points(self):
        return self.means_raw.shape[0]

    @property
    def deleted(self):
        return Tensor(self._deleted if self._deleted is not None else np.zeros(self.num_points, bool))

    def has_deleted_mask(self):
        return self._deleted is not None

    def soft_delete(self, mask):
        m = np.asarray(mask._a, bool)
        if self._deleted is None:
            self._deleted = np.zeros(self.num_points, bool)
        self._deleted |= m
        return Tensor(m)

    def undelete(self, mask):
        if self._deleted is not None:
            self._deleted &= ~np.asarray(mask._a, bool)


class SceneNode:
    def __init__(self, scene, name, data=None, parent=-1, ntype=NodeType.SPLAT):
        self._scene = scene
        self.id = scene._next_id
        scene._next_id += 1
        self.uuid = str(_uuid.uuid4())
        self.name = name
        self.type = ntype
        self.parent_id = parent
        self.visible = True
        self._data = data
        self._local = np.eye(4)

    @property
    def gaussian_count(self):
        return self._data.num_points if self._data is not None else 0

    def splat_data(self):
        return self._data

    @property
    def local_transform(self):
        return tuple(tuple(r) for r in self._local)

    @property
    def world_transform(self):
        M = self._local.copy()
        p = self._scene.get_node_by_id(self.parent_id)
        while p is not None:
            M = p._local @ M
            p = self._scene.get_node_by_id(p.parent_id)
        return tuple(tuple(r) for r in M)


class Scene:
    def __init__(self):
        self._nodes = []
        self._next_id = 0
        self._mask = None
        self.notified = 0

    def is_valid(self):
        return True

    # nodes
    def get_nodes(self, type=None):
        return [n for n in self._nodes if type is None or n.type == type]

    def get_node(self, name):
        return next((n for n in self._nodes if n.name == name), None)

    def get_node_by_id(self, i):
        return next((n for n in self._nodes if n.id == i), None)

    def get_node_by_uuid(self, u):
        return next((n for n in self._nodes if n.uuid == u), None)

    def add_group(self, name, parent=-1):
        n = SceneNode(self, name, None, parent, NodeType.GROUP)
        self._nodes.append(n)
        return n.id

    def _insert(self, node, at=None):
        self._nodes.insert(len(self._nodes) if at is None else at, node)
        self._resize_mask()

    def _resize_mask(self):
        total = sum(n.gaussian_count for n in self._nodes if n.type == NodeType.SPLAT)
        if self._mask is not None and len(self._mask) != total:
            self._mask = None          # LichtFeld drops a mask of the wrong size

    def add_splat(self, name, means, sh0, shN, scaling, rotation, opacity, sh_degree=0,
                  scene_scale=1.0, parent=-1, transient=False):
        data = SplatData(means._a, sh0._a, shN._a, scaling._a, rotation._a, opacity._a, scene_scale)
        node = SceneNode(self, name, data, parent)
        node.sh_degree = sh_degree
        self._insert(node)
        if not transient:
            pos = len(self._nodes) - 1
            undo.push("Add Splat", lambda: self._remove(node), lambda: self._insert(node, pos))
        return node.id

    def _remove(self, node):
        self._nodes.remove(node)
        self._resize_mask()

    def remove_node(self, name, keep_children=False):
        n = self.get_node(name)
        if n is not None:
            self._remove(n)

    def set_node_transform(self, name, M):
        n = self.get_node(name)
        old = n._local.copy()
        new = np.asarray(M, np.float64).reshape(4, 4)
        undo.push("Transform", lambda: setattr(n, "_local", old), lambda: setattr(n, "_local", new))
        n._local = new

    # selection
    @property
    def selection_mask(self):
        return None if self._mask is None else Tensor(self._mask)

    def set_selection_mask(self, mask):
        self._mask = np.asarray(mask, np.uint8).copy()

    def notify_changed(self):
        self.notified += 1


# ------------------------------------------------------------- undo
class _Undo:
    def __init__(self):
        self.stack, self.redo_stack, self._tx = [], [], None

    def push(self, name, u, r, **kw):
        if self._tx is not None:
            self._tx.append((u, r))
        else:
            self.stack.append((name, [(u, r)]))
            self.redo_stack.clear()

    class _Tx:
        def __init__(self, owner, name):
            self.owner, self.name = owner, name

        def __enter__(self):
            self.owner._tx = []
            return self

        def add(self, u, r):
            r()                                    # like py_command.cpp: redo runs now
            self.owner._tx.append((u, r))

        def __exit__(self, *exc):
            entries, self.owner._tx = self.owner._tx, None
            if exc[0] is None and entries:
                self.owner.stack.append((self.name, entries))
                self.owner.redo_stack.clear()
            return False

    def transaction(self, name="Grouped Changes"):
        return _Undo._Tx(self, name)

    def undo(self):
        if not self.stack:
            return False
        name, entries = self.stack.pop()
        for u, _ in reversed(entries):
            u()
        self.redo_stack.append((name, entries))
        return True

    def redo(self):
        if not self.redo_stack:
            return False
        name, entries = self.redo_stack.pop()
        for _, r in entries:
            r()
        self.stack.append((name, entries))
        return True

    def can_undo(self):
        return bool(self.stack)

    def get_undo_name(self):
        return self.stack[-1][0] if self.stack else ""


undo = _Undo()


class ViewInfo:
    def __init__(self, R, T, width=640, height=480, fov_y=50.0):
        self.rotation = Tensor(np.asarray(R, np.float32))
        self.translation = Tensor(np.asarray(T, np.float32))
        self.width, self.height, self.fov_y = width, height, fov_y
        self.fov_x = fov_y


_queue = []


def _pump():
    """Run the scheduled UI callbacks (what LichtFeld's UI thread does each frame)."""
    while _queue:
        _queue.pop(0)()


def install():
    """Register the fake as ``lichtfeld`` (only if the real one is not importable)."""
    if "lichtfeld" in sys.modules:
        return sys.modules["lichtfeld"]
    lf = types.ModuleType("lichtfeld")
    state = {"scene": None, "view": None}
    lf.Tensor = Tensor
    lf.scene = types.SimpleNamespace(NodeType=NodeType)
    lf.undo = undo
    lf.get_scene = lambda: state["scene"]
    lf.get_current_view = lambda panel="main": state["view"]
    lf.has_selection = lambda: False
    lf.get_selected_node_name = lambda: ""
    lf.log = types.SimpleNamespace(info=print, warn=print, error=print, debug=print)
    lf.register_class = lambda cls: None
    lf.unregister_class = lambda cls: None

    class Panel:
        pass
    lf.ui = types.SimpleNamespace(
        Panel=Panel,
        PanelSpace=types.SimpleNamespace(MAIN_PANEL_TAB=0),
        PollDependency=types.SimpleNamespace(SCENE=0, SELECTION=1, TRAINING=2),
        # Deferred like the real one: callbacks run later, when the test pumps
        # (running them inline hid a bug where a callback used a name Python
        # had already unbound).
        schedule_on_ui_thread=_queue.append,
        pump=_pump,
        request_redraw=lambda delay=0.0: None,
    )
    lf._state = state
    sys.modules["lichtfeld"] = lf
    return lf
