# Splat Repair for LichtFeld Studio

A LichtFeld Studio plugin for repairing Gaussian splat scenes with the Splat Repair engine. It works on the open scene and provides two repair tools:

| Tool | Use it for | Requirements |
| --- | --- | --- |
| Fast Fill | Extend nearby surface splats across a selected defect. | Base plugin dependencies. CPU copy mode works without a GPU. |
| Deep Fill | Inpaint a rendered view of the defect, then fit splats to the filled image. | Optional PyTorch, CUDA, gsplat, and an inpainter. An NVIDIA GPU is recommended. |

Each repair creates a patch node and is applied as one LichtFeld undo step where the host supports undo transactions. The plugin does not modify the source file on disk.

The engine in `splat_repair/engine/splatcore/` is vendored from Splat Repair commit `cef0d2c7ed9c44402bb59ec22b980117fa4c4162`. Its upstream license and notices are retained in that directory.

## Install

### Install from the LichtFeld Studio Plugin Marketplace

1. In LichtFeld Studio, select the **Plugins** button on the left toolbar to open the Plugin Marketplace.

   ![Plugins button in the LichtFeld Studio toolbar](docs/assets/open-marketplace-from-toolbar.png)

2. Expand **GitHub URL or shorthand** if needed, paste this public repository URL, and select **Install**:

   `https://github.com/Draftmode25/splat-repair-lichtfeld-plugin`

   ![Plugin Marketplace with the repository URL entered and Install highlighted](docs/assets/enter-github-url-to-install.png)

3. Wait for installation to finish. Then find **Splat Repair** in the Plugins panel and enable it if it is not already enabled.

This installs the plugin directly from GitHub into the LichtFeld installation. It does not mean the plugin has been reviewed, endorsed, or added to the browsable registry catalog. LichtFeld Studio displays its own warning that community plugins are used at the user's risk.

The plugin currently targets LichtFeld Studio 0.5.4 or newer. The integration has been developed against 0.5.4 and 0.5.5 APIs.

### Install a local checkout on Windows

1. Clone or download this repository.
2. From the repository folder, run:

   ```powershell
   powershell -ExecutionPolicy Bypass -File install.ps1
   ```

   This creates a junction from `%USERPROFILE%\.lichtfeld\plugins\splat_repair` to the plugin folder. To install a copy instead, add `-Copy`.
3. Start LichtFeld Studio and enable the plugin in its Plugins panel if needed. The **Splat Repair** tab appears in the main panel.

When installed through the Marketplace, LichtFeld reads the root `pyproject.toml` to set up the plugin environment. The Windows checkout installer links directly to the implementation package, which keeps its development manifest at `splat_repair/pyproject.toml`. See the [User Guide](docs/USER_GUIDE.md) for the repair workflow, Deep Fill setup, and troubleshooting.

## Documentation

- [User Guide](docs/USER_GUIDE.md): install, use Fast Fill and Deep Fill, configure dependencies, resolve common errors.
- [Development Guide](docs/DEVELOPMENT.md): repository layout, local setup, test commands, contribution and release checklist.
- [Changelog](CHANGELOG.md): version history.

## Current release status

This is an independently maintained community plugin. It is not an official LichtFeld Studio plugin, has not been reviewed or endorsed by the LichtFeld maintainers, and is not a browsable registry catalog listing. The repository owner has not independently reviewed every part of the code and does not claim that this is a production-ready or fully audited release. Review the Development Guide checklist before relying on it in important work, and keep backups of your scenes.

## Development disclosure and use at your own risk

This plugin was developed with substantial assistance from OpenAI ChatGPT Codex and Anthropic Claude Code. The repository owner is not a professional software developer and has not independently reviewed every part of the implementation. AI assistance does not replace testing, security review, or legal review.

The plugin is provided "as is" to the extent permitted by applicable law, without warranties. Use it at your own risk and keep backups of your work. This notice explains the project's status, but it does not guarantee exemption from liability where applicable law does not allow one.

## License

The plugin integration is licensed under Apache-2.0. The vendored engine retains its own license, copyright, and third-party notices. See [LICENSE](LICENSE) and `splat_repair/engine/splatcore/` before redistribution.
