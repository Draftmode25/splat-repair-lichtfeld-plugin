# Splat Repair for LichtFeld Studio

A LichtFeld Studio plugin for repairing Gaussian splat scenes with the Splat Repair engine. It works on the open scene and provides two repair tools:

| Tool | Use it for | Requirements |
| --- | --- | --- |
| Fast Fill | Extend nearby surface splats across a selected defect. | Base plugin dependencies. CPU copy mode works without a GPU. |
| Deep Fill | Inpaint a rendered view of the defect, then fit splats to the filled image. | Optional PyTorch, CUDA, gsplat, and an inpainter. An NVIDIA GPU is recommended. |

Each repair creates a patch node and is applied as one LichtFeld undo step where the host supports undo transactions. The plugin does not modify the source file on disk.

The engine in `splat_repair/engine/splatcore/` is vendored from Splat Repair commit `cef0d2c7ed9c44402bb59ec22b980117fa4c4162`. Its upstream license and notices are retained in that directory.

## Install

The plugin currently targets LichtFeld Studio 0.5.4 or newer. The integration has been developed against 0.5.4 and 0.5.5 APIs. The supplied installer is for Windows.

1. Clone or download this repository.
2. From the repository folder, run:

   ```powershell
   powershell -ExecutionPolicy Bypass -File install.ps1
   ```

   This creates a junction from `%USERPROFILE%\.lichtfeld\plugins\splat_repair` to the plugin folder. To install a copy instead, add `-Copy`.
3. Start LichtFeld Studio and enable the plugin in its Plugins panel if needed. The **Splat Repair** tab appears in the main panel.

LichtFeld installs the base Python dependencies from `splat_repair/pyproject.toml` when it sets up the plugin environment. See the [User Guide](docs/USER_GUIDE.md) for the repair workflow, Deep Fill setup, and troubleshooting.

## Documentation

- [User Guide](docs/USER_GUIDE.md): install, use Fast Fill and Deep Fill, configure dependencies, resolve common errors.
- [Development Guide](docs/DEVELOPMENT.md): repository layout, local setup, test commands, contribution and release checklist.
- [Changelog](CHANGELOG.md): version history.

## Current release status

This repository is being prepared for the author's testing. It has not been published as an official LichtFeld registry plugin. Do not treat the current version as a tested stable release. Before publishing, follow the verification checklist in the Development Guide and confirm the current submission process with LichtFeld maintainers if an in-app registry listing is desired.

## License

The plugin integration is licensed under Apache-2.0. The vendored engine retains its own license, copyright, and third-party notices. See [LICENSE](LICENSE) and `splat_repair/engine/splatcore/` before redistribution.
