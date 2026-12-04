# Changelog

## Unreleased

- Remove the Clone Stamp tool and its viewport interaction from the plugin.
- Keep Fast Fill, Deep Fill, Dependencies, and History in the panel.
- Expand the README and add separate user and development guides.

## 0.1.1

- Make CUDA toolkit and Python import libraries discoverable when gsplat builds on Windows.
- Report CUDA build failures by their actual cause.
- Add the LichtFeld embedded runtime DLL directories so LaMa can load OpenCV.
- Pin OpenCV headless to a wheel that works with the embedded Python runtime.
- Add an optional GPU Deep Fill smoke test and Windows CI for the CPU suite.
