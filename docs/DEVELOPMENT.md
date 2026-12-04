# Development Guide

This repository contains the LichtFeld integration and a vendored copy of the Splat Repair engine. The plugin exposes Fast Fill and Deep Fill. Clone Stamp code is retained only inside the upstream engine where it is part of that vendored source; it is not registered, shown, or called by the plugin.

## Repository layout

```text
install.ps1                     Windows junction or copy installer
__init__.py                     Marketplace entry point forwarding lifecycle calls
pyproject.toml                  Marketplace manifest and base Python dependencies
splat_repair/
  __init__.py                   Plugin lifecycle and capability registration
  ui.py                          Main panel, Fast Fill, Deep Fill, Dependencies, History
  controller.py                  Settings and repair job orchestration
  bridge.py                      LichtFeld scene snapshots and undo-aware edits
  jobs.py                        Worker jobs and UI-thread handoff
  deps.py                        Dependency status and optional Deep Fill setup
  pyproject.toml                 Development environment and engine dependency lock
  engine/
    __init__.py                  LichtFeld-free adapter for Fast Fill and Deep Fill
    convert.py                   Array, selection, camera, and coordinate conversions
    splatcore/                   Vendored Splat Repair engine and its notices
  tests/                         Local plugin and vendored engine test scripts
docs/
  USER_GUIDE.md                  Installation and user workflows
  DEVELOPMENT.md                 This guide
```

## Runtime design

The bridge snapshots selected scene data on LichtFeld's UI thread. Engine work receives owned NumPy arrays and runs through the job runner. The result is passed back to the UI thread, checked against the scene snapshot, and applied as a patch node plus soft deletion of replaced splats. The plugin uses LichtFeld's undo transaction when available and has a plugin-local undo fallback.

Deep Fill dependencies are separate from the plugin's base environment. The installer places the large CUDA and inpainting packages under the user's LichtFeld data directory so they do not get removed by plugin environment synchronization or trigger reloads while installing.

## Local development

Requirements for the CPU suite are Python 3.10 or newer, `uv`, NumPy, SciPy, Pillow, and Zstandard. From the repository root:

```powershell
uv sync --project splat_repair
uv run --project splat_repair python splat_repair\tests\run_tests.py
```

Run only tests for the LichtFeld plugin integration:

```powershell
uv run --project splat_repair python splat_repair\tests\run_tests.py --plugin
```

The scripts use a fake `lichtfeld` module for scene, selection, and undo behavior outside the application. GPU and Deep Fill behavior still needs a smoke test in a supported LichtFeld installation with the optional packages and weights configured. The optional synthetic GPU check is:

```powershell
splat_repair\.venv\Scripts\python.exe splat_repair\tests\deep_smoke.py
```

Install a working checkout into LichtFeld with `install.ps1`. The default junction makes code edits visible to the plugin after reload. Use `install.ps1 -Copy` to install a standalone copy. The Marketplace installs the public repository root, so the root manifest and forwarding entry point are kept alongside the nested implementation package.

## Contribution workflow

1. Fork the repository on GitHub and clone your fork.
2. Create a topic branch for one change.
3. Make the change and update relevant documentation. Keep the vendored engine's license files, notices, and third-party licenses intact. Avoid unrelated changes to `splat_repair/engine/splatcore/`.
4. Run the CPU suite. If a change touches Deep Fill, also verify it in LichtFeld with the optional dependencies installed.
5. Open a pull request describing the change, the user-visible effect, and the verification performed.

A GitHub account lets you fork a repository and contribute pull requests. A separate LichtFeld core contributor registration is not required to work on this standalone plugin. An in-app registry listing may have its own submission steps. Confirm the current process with LichtFeld maintainers when preparing a public listing.

## Preparing a GitHub release

Do not publish a release until the author has completed product testing. Before creating a tag or GitHub release:

- Confirm the plugin installs on a clean supported LichtFeld setup.
- Test Fast Fill on a representative scene and confirm undo and redo.
- Test Deep Fill with the supported CUDA, gsplat, inpainter, and weight setup. Check the missing dependency, failed install, cancelled job, and rejected image-fit states.
- Confirm panel layout, collapsible sections, progress display, and tooltips in the application.
- Run the CPU suite and review platform-specific messages in the output.
- Review the changelog, version in `splat_repair/pyproject.toml`, plugin description, documentation, repository license, and upstream notices.
- Build a release archive that contains the plugin source and licenses, but not `.venv`, caches, or local Deep Fill weights.
- Publish the source repository or release archive. Keep any LichtFeld registry submission as a separate maintainer process.

The project is not published as an official LichtFeld registry plugin at this time.

## Licensing

The integration code is covered by the repository's Apache-2.0 license. The vendored engine has its own Apache-2.0 license and notices under `splat_repair/engine/splatcore/`. Preserve both sets of licensing information when redistributing. Deep Fill weights and their training dataset have separate terms. Review those terms for the intended use.
