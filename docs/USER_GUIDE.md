# User Guide

This guide covers the two tools exposed by the plugin: Fast Fill and Deep Fill. Clone Stamp is not part of the plugin interface.

## Install on Windows

LichtFeld Studio 0.5.4 or newer is required. From a repository checkout, open PowerShell in the repository folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

The default install creates a junction at `%USERPROFILE%\.lichtfeld\plugins\splat_repair`. Use `-Copy` for a separate copy. Start LichtFeld Studio and enable **Splat Repair** in the Plugins panel if it is not already enabled. The plugin panel is named **Splat Repair**.

LichtFeld sets up the plugin's Python environment from `splat_repair/pyproject.toml`. The base dependencies are NumPy, SciPy, Pillow, and Zstandard. Fast Fill is available after this setup.

## Fast Fill

1. Select the splats around the defect with a LichtFeld selection tool. A ring around an empty hole is useful when the hole contains no splats to select.
2. Frame the area in the viewport. Fast Fill can use the current view to choose the visible side of the surface.
3. Open **Fast Fill** and choose **Fast Fill selection**.
4. Use **Surface fit** for less common controls. The main controls adjust donor reach, splat density, surface relief, colour smoothing, and seam feathering.
5. Use LichtFeld Undo (`Ctrl+Z`) to undo the repair. The History section also reports recent repairs and exposes plugin undo on host versions without native transaction support.

The engine makes a snapshot of the nearby scene data, computes the repair in the background, then applies the result on the UI thread. A repair normally adds a new patch node alongside the source node. Later repairs can use earlier patch nodes as donors.

## Deep Fill

Deep Fill adds an image inpainting and fitting stage to the geometric fill. It can take several minutes on CPU. An NVIDIA GPU is recommended.

1. Select the defect and frame the full area in the viewport.
2. Open **Dependencies**. Check that the optional packages are available. Use **Install missing packages** if needed.
3. Use **Check GPU / gsplat** to verify the CUDA runtime and compile or load gsplat. The first build can take several minutes and requires a compatible CUDA Toolkit and Microsoft C++ build tools on Windows.
4. Use **Download LaMa weights** once if the panel reports that the weights are not installed. The file is about 200 MB. The button changes to **Verify weights** after the file is found.
5. Open **Deep Fill** and select a picture source, then choose **Deep Fill selection**.

Picture source options:

- **Auto** lets the engine choose a suitable fill path.
- **LaMa, wide view** renders a wider view of the repair area, inpaints it, then fits the splats.
- **Wide view count** sets how many camera angles LaMa fills in wide-view mode. `1` uses the straight-on view; higher values add tilted views and take longer. This controls the input images for inpainting, not the fit's separate held-out quality checks. It applies when LaMa wide view is selected or Auto chooses that path.
- **Tight patch view** uses a narrower view around the patch.
- **Current LichtFeld viewport** uses the visible viewport image, so keep the complete defect in view.

The Dependencies section reports base packages, Deep Fill packages, GPU status, and LaMa weight status. Deep Fill packages are installed in a separate user directory, outside the watched plugin folder. Its default location is `%USERPROFILE%\.lichtfeld\splat_repair_deep\site-packages`; set `SPLAT_REPAIR_DEEP_DIR` to use another location. LaMa weights are in the PyTorch Hub checkpoint cache. Set `TORCH_HOME` to change that cache location.

Deep Fill keeps the geometric result if its image fit is rejected. The job status explains why the image fit was not applied.

## Troubleshooting

### The Splat Repair tab is missing

Confirm the plugin folder exists at `%USERPROFILE%\.lichtfeld\plugins\splat_repair`, enable it in the Plugins panel, then restart or reload plugins. To inspect plugin load errors from LichtFeld's Python console:

```python
import lichtfeld as lf
lf.plugins.discover()
lf.plugins.load("splat_repair")
print(lf.plugins.get_error("splat_repair"))
```

### Fast Fill reports missing packages

Allow LichtFeld to finish creating the plugin environment. The base packages are declared in `splat_repair/pyproject.toml` and are installed by the host's plugin setup.

### Deep Fill reports missing packages or no GPU

Open **Dependencies** and check the displayed status. Install missing packages, then run **Check GPU / gsplat**. A CUDA capable PyTorch build and a working CUDA toolchain are needed for the GPU path. The CPU backend can be selected in Deep Fill settings, but it is much slower.

### The install or download button disappears

The panel changes its actions based on detected files. If all optional packages are detected, the install action is hidden. If `big-lama.pt` exists in the displayed weights path, the button says **Verify weights** instead of **Download LaMa weights**.

### Deep Fill completes without applying the image fit

Read the job message. The plugin intentionally retains the geometric fill when the fit is rejected, for example when the chosen view does not show enough of the selected area. Frame the whole defect and try again with another picture source.

### Undo

Each repair is grouped as one LichtFeld undo step when `lf.undo.transaction` is available. If the host build does not provide transactions, use **Undo last (plugin)** in History. Avoid making unrelated scene changes between a repair and plugin-local undo.

## Privacy and scene data

Repairs run on a snapshot of scene arrays in the local LichtFeld process. The plugin does not upload the scene. Deep Fill downloads model packages or LaMa weights only when the user requests installation or download.
