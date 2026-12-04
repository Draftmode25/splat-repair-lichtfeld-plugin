"""Dependency status and the optional Deep Fill environment.

Base dependencies (``numpy``, ``scipy``, ``pillow``, ``zstandard``) are the
ones splat-repair's ``core/requirements.txt`` lists. They are declared in
``pyproject.toml`` ``[project].dependencies``; LichtFeld installs them into
the plugin's own ``.venv`` with ``uv sync`` when the plugin loads. With them
Fast Fill works.

Deep Fill additionally needs PyTorch with CUDA, gsplat and LaMa
(``simple-lama-inpainting``). Those are deliberately NOT in
``[project].dependencies``:

* ``uv sync`` is exact: every hot reload that touches ``pyproject.toml``
  would re-resolve 3 GB of CUDA wheels, and a plain ``uv sync`` removes
  whatever is not declared.
* splat-repair's ``core/setup_deep.py`` documents why the install order
  matters: ``simple-lama-inpainting`` must go in with ``--no-deps`` or it
  replaces the CUDA build of torch with the CPU one, and gsplat needs a
  one-line patch before MSVC accepts its build flags.

So Deep Fill gets its own directory, **outside** the plugin folder (installing
into the watched plugin folder would trigger hot reloads mid-install)::

    ~/.lichtfeld/splat_repair_deep/site-packages      (override: SPLAT_REPAIR_DEEP_DIR)

filled with ``uv pip install --target`` in the order and with the versions
``setup_deep.py`` pins, and appended to ``sys.path`` (after the plugin venv, so
the venv's NumPy stays the one in use) when Deep Fill is first needed. If torch
is already importable from elsewhere (e.g. LichtFeld's shared
``~/.lichtfeld/venv`` via ``lf.packages.install_torch()``), that is used as is.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

PLUGIN_DIR = Path(__file__).resolve().parent
_DLL_DIRECTORY_HANDLES = {}

# The versions splat-repair's core/setup_deep.py was tested with.
TORCH = "2.9.1"
TORCHVISION = "0.24.1"
GSPLAT = "1.5.3"
SIMPLE_LAMA = "0.1.2"
OPENCV_HEADLESS = "4.12.0.88"
CUDA = "cu128"
TORCH_INDEX = "https://download.pytorch.org/whl/" + CUDA

BASE_MODULES = (("numpy", "numpy"), ("scipy", "scipy"), ("PIL", "pillow"), ("zstandard", "zstandard"))
DEEP_MODULES = (("torch", "torch (CUDA)"), ("gsplat", "gsplat"),
                ("simple_lama_inpainting", "simple-lama-inpainting"), ("cv2", "opencv (fallback inpainter)"))


def deep_home() -> Path:
    env = os.environ.get("SPLAT_REPAIR_DEEP_DIR")
    return Path(env).expanduser() if env else Path.home() / ".lichtfeld" / "splat_repair_deep"


def deep_site() -> Path:
    return deep_home() / "site-packages"


def lama_weights_path() -> Path:
    """Return Torch Hub's LaMa checkpoint path without importing torch in the UI."""
    torch_home = os.environ.get("TORCH_HOME")
    if not torch_home:
        cache_home = os.environ.get("XDG_CACHE_HOME")
        base = Path(cache_home).expanduser() if cache_home else Path.home() / ".cache"
        torch_home = str(base / "torch")
    return Path(torch_home).expanduser() / "hub" / "checkpoints" / "big-lama.pt"


def activate_deep_env() -> bool:
    """Put the Deep Fill directory on ``sys.path`` (and its tools on PATH). Idempotent."""
    site = deep_site()
    if not site.is_dir():
        return False
    s = str(site)
    if s not in sys.path:
        sys.path.append(s)                  # after the venv: the venv's numpy wins
        importlib.invalidate_caches()
    # Windows does not search LichtFeld's embedded Python/vcpkg directories
    # when loading ABI3 extensions such as OpenCV. Retain these handles for
    # the process lifetime so LaMa can import cv2 from the isolated target.
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        runtime = Path(sys.base_prefix)
        for path in (site, runtime, runtime.parent.parent / "bin"):
            if not path.is_dir():
                continue
            key = str(path.resolve()).casefold()
            if key not in _DLL_DIRECTORY_HANDLES:
                try:
                    _DLL_DIRECTORY_HANDLES[key] = os.add_dll_directory(str(path))
                except OSError:
                    pass
    # gsplat's JIT build looks for ``ninja`` on PATH; --target puts console
    # scripts into <target>/bin and the binary lives in ninja/data/bin.
    for extra in (site / "bin", site / "ninja" / "data" / "bin"):
        if extra.is_dir() and str(extra) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = str(extra) + os.pathsep + os.environ.get("PATH", "")
    return True


def find(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def quick_status() -> dict:
    """What is importable, without importing anything heavy. Safe on the UI thread."""
    activate_deep_env()
    return {
        "base": {label: find(mod) for mod, label in BASE_MODULES},
        "deep": {label: find(mod) for mod, label in DEEP_MODULES},
        "deepDir": str(deep_site()),
        "deepDirExists": deep_site().is_dir(),
        "lamaWeights": lama_weights_path().is_file(),
        "lamaWeightsPath": str(lama_weights_path()),
    }


def probe_gpu() -> dict:
    """The real check: import torch, CUDA, a trivial gsplat render. Worker thread only.

    Uses splatcore's own ``gpu.available()`` (which also forces gsplat's CUDA
    extension to load/compile), after clearing its cached answer so an
    install made in this session is seen.
    """
    activate_deep_env()
    out = {"torch": None, "cuda": None, "gpu": False, "gpuDetail": "", "inpainter": None}
    try:
        import torch
        out["torch"] = torch.__version__
        out["cuda"] = torch.version.cuda if torch.cuda.is_available() else None
    except Exception as e:                       # noqa: BLE001
        out["gpuDetail"] = "PyTorch: %s" % e
        return out
    # Always import the engine as top-level ``splatcore`` (engine/__init__.py
    # puts it on sys.path). Importing it a second time under the package path
    # would create a second copy with its own caches.
    from . import engine  # noqa: F401
    import splatcore.gpu as g
    g._CACHE.pop("status", None)
    ok, why = g.available()
    out["gpu"], out["gpuDetail"] = bool(ok), str(why)
    if find("simple_lama_inpainting"):
        out["inpainter"] = "LaMa"
    elif find("cv2"):
        out["inpainter"] = "OpenCV"
    return out


def lama_weights(log: Callable[[str], None] = print) -> str:
    """Download (once) and verify the LaMa weights splatcore pins (sha256). Worker thread."""
    activate_deep_env()
    from . import engine  # noqa: F401 - puts splatcore on sys.path
    from splatcore.deep import _lama_weights
    log("Fetching / verifying LaMa weights (about 200 MB, once) ...")
    path = _lama_weights()
    log("LaMa weights: %s" % path)
    return path


# ----------------------------------------------------------------- installer
def _uv() -> Optional[str]:
    try:
        import lichtfeld as lf
        p = lf.packages.uv_path()
        if p and Path(p).exists():
            return str(p)
    except Exception:                            # noqa: BLE001
        pass
    return shutil.which("uv")


def _python() -> Optional[str]:
    """The interpreter whose ABI the wheels must match: the plugin venv's, else LichtFeld's."""
    for cand in (PLUGIN_DIR / ".venv" / "Scripts" / "python.exe", PLUGIN_DIR / ".venv" / "bin" / "python"):
        if cand.exists():
            return str(cand)
    try:
        import lichtfeld as lf
        p = lf.packages.embedded_python_path()
        if p and Path(p).exists():
            return str(p)
    except Exception:                            # noqa: BLE001
        pass
    exe = Path(sys.executable)
    return str(exe) if exe.name.lower().startswith("python") else None


def install_commands(uv: str, python: str, target: Path) -> list:
    """The install, step by step -- splat-repair's setup_deep.py order, into ``target``."""
    base = [uv, "pip", "install", "--python", python, "--target", str(target)]
    return [
        ("PyTorch %s with CUDA (%s)" % (TORCH, CUDA),
         base + ["torch==" + TORCH, "torchvision==" + TORCHVISION, "--index-url", TORCH_INDEX]),
        ("Build tools for gsplat",
         base + ["ninja", "packaging", "jaxtyping", "rich", "typing_extensions"]),
        # --no-deps: gsplat's deps are the line above plus numpy/torch, which are present.
        ("gsplat %s (compiles its CUDA extension on first use)" % GSPLAT,
         base + ["--no-deps", "gsplat==" + GSPLAT]),
        # --no-deps: it pins torch loosely and would pull the CPU build over the CUDA one.
        ("LaMa (simple-lama-inpainting %s, without touching PyTorch)" % SIMPLE_LAMA,
         base + ["--no-deps", "simple-lama-inpainting==" + SIMPLE_LAMA]),
        # opencv's only dependency is numpy, which the venv already has.
        ("OpenCV (fallback inpainter) and fire",
         base + ["fire"]),
        ("OpenCV headless %s" % OPENCV_HEADLESS,
         base + ["--upgrade", "--no-deps", "opencv-python-headless==" + OPENCV_HEADLESS]),
    ]


def install_deep(log: Callable[[str], None], should_stop: Callable[[], bool] = lambda: False) -> bool:
    """Install the Deep Fill packages. Blocking; run on a worker thread."""
    uv, py = _uv(), _python()
    if not uv:
        raise RuntimeError("uv was not found (LichtFeld ships it; lf.packages.uv_path() returned nothing).")
    if not py:
        raise RuntimeError("Could not find the Python interpreter the plugin runs on.")
    target = deep_site()
    target.mkdir(parents=True, exist_ok=True)
    log("Target: %s" % target)
    log("Python: %s" % py)
    for title, cmd in install_commands(uv, py, target):
        if should_stop():
            log("Stopped.")
            return False
        log("== %s" % title)
        log("   $ " + " ".join(cmd[:3]) + " ... " + " ".join(a for a in cmd[6:] if not a.startswith("http")))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for line in proc.stdout:                 # type: ignore[union-attr]
            line = line.rstrip()
            if line:
                log("   " + line)
        if proc.wait() != 0:
            raise RuntimeError("Step failed: %s (exit %d). See the log." % (title, proc.returncode))
    log("== Patching gsplat for MSVC")
    log("   " + patch_gsplat(target))
    activate_deep_env()
    log("Deep Fill packages installed. Use 'Check GPU' to verify (the first check compiles gsplat: minutes, once).")
    return True


def patch_gsplat(site: Path) -> str:
    """splat-repair's setup_deep.patch_gsplat, pointed at ``site``.

    gsplat passes the GCC-only ``-Wno-attributes`` to MSVC, which fails with
    ``error D8021``; the flag is dropped on Windows.
    """
    path = Path(site) / "gsplat" / "cuda" / "_backend.py"
    try:
        src = path.read_text(encoding="utf-8")
    except OSError as e:
        return "cannot read %s: %s" % (path, e)
    if 'os.name != "nt"' in src and "-Wno-attributes" in src:
        return "already patched"
    new = re.sub(
        r'extra_cflags\s*=\s*\[opt_level,\s*"-Wno-attributes"\]',
        'extra_cflags = [opt_level]\n'
        '        # MSVC reads -Wno-attributes as /Wno-attributes and refuses it\n'
        '        # with "error D8021"; the flag is GCC/Clang only.\n'
        '        if os.name != "nt":\n'
        '            extra_cflags.append("-Wno-attributes")',
        src)
    if new == src:
        return "nothing to patch (different gsplat version?)"
    path.write_text(new, encoding="utf-8")
    return "patched %s" % path
