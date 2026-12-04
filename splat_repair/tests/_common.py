"""Shared helpers for the plugin tests: import paths and a synthetic scan."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
ROOT = os.path.dirname(PLUGIN)
ENGINE = os.path.join(PLUGIN, "engine")
for p in (ROOT, ENGINE, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import fake_lf                                 # noqa: E402
fake_lf.install()                              # the package __init__ imports lichtfeld
from splatcore.io import SplatSet, SH_C0      # noqa: E402


def surface(n=20000, extent=5.0, seed=0, sh=15, height=lambda x, y: 0.0 * x):
    """Splats on z = height(x, y) with a periodic tone (like upstream test_repair.make_surface)."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-extent, extent, size=(n, 2))
    z = height(xy[:, 0], xy[:, 1])
    tone = 0.5 + 0.2 * np.sin(xy[:, 0] * 5.0) * np.cos(xy[:, 1] * 5.0)
    rgb = np.column_stack([tone, tone * 0.85, tone * 0.7])
    q = rng.normal(size=(n, 4))
    return SplatSet(
        xyz=np.column_stack([xy, z]).astype(np.float32),
        f_dc=((rgb - 0.5) / SH_C0).astype(np.float32),
        f_rest=rng.normal(0, 0.01, (n, sh, 3)).astype(np.float32),
        opacity=rng.uniform(1.5, 3.5, n).astype(np.float32),
        scale=rng.uniform(np.log(0.03), np.log(0.06), (n, 3)).astype(np.float32),
        rot=(q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32),
    )


def run_all(namespace):
    fails = 0
    for name, fn in sorted(namespace.items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   ", name)
            except Exception as e:             # noqa: BLE001
                fails += 1
                import traceback
                traceback.print_exc()
                print("FAIL ", name, "-", e)
    print("%d failed" % fails)
    sys.exit(1 if fails else 0)
