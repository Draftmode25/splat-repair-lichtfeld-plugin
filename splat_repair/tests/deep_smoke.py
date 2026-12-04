"""Optional end-to-end Deep Fill smoke test. Run inside the plugin environment.

Requires the optional CUDA packages, built gsplat extension, LaMa weights and
an NVIDIA GPU. It compares the geometric and deep fills on the same synthetic
surface and fails if Deep Fill falls back to the unchanged geometric patch.
"""
import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN_ROOT.parent))
sys.path.insert(0, str(PLUGIN_ROOT / "tests"))

import fake_lf

fake_lf.install()

from splat_repair import deps, engine  # noqa: E402

deps.activate_deep_env()
status = deps.probe_gpu()
if not status["gpu"]:
    raise SystemExit("Deep Fill GPU check failed: " + status["gpuDetail"])

import torch  # noqa: E402
from _common import surface  # noqa: E402
from splat_repair.engine import Workspace  # noqa: E402

weights = Path(torch.hub.get_dir()) / "checkpoints" / "big-lama.pt"
if not weights.is_file():
    raise SystemExit("LaMa weights are missing. Fetch them from the plugin Dependencies panel first.")

import numpy as np  # noqa: E402

s = surface(20000, seed=1)
ws = Workspace(splats=s, alive=np.ones(s.n, bool))
selected = np.flatnonzero(np.hypot(s.xyz[:, 0], s.xyz[:, 1]) < 0.8)
params = {"seed": 1}
fast = engine.fast_fill(ws, selected, [0, 0, -1], params, engine="copy", objects=False)
deep = engine.deep_fill(
    ws, selected, [0, 0, -1], params,
    {"backend": "gpu", "inpainter": "lama", "steps": 50},
    fill="lama", objects=False,
)

if not deep.info.get("deep"):
    raise AssertionError("Deep Fill was rejected: %s" % (deep.info.get("rejected"),))
dc_delta = float(np.abs(deep.added.f_dc - fast.added.f_dc).mean())
if dc_delta <= 1e-5:
    raise AssertionError("Deep Fill was accepted but did not change the fitted splat colours")

print("Deep Fill passed: %s; %.1f%% lower image-fit error; mean DC delta %.6f" % (
    deep.info.get("backend"),
    100.0 * (deep.info["errBefore"] - deep.info["errAfter"]) / deep.info["errBefore"],
    dc_delta,
))
