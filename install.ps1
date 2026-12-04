# Link (default) or copy the plugin into LichtFeld Studio's plugin folder.
#
#   powershell -ExecutionPolicy Bypass -File install.ps1          # junction: edits here hot-reload
#   powershell -ExecutionPolicy Bypass -File install.ps1 -Copy    # plain copy
#
# Target: %USERPROFILE%\.lichtfeld\plugins\splat_repair
param([switch]$Copy)

$ErrorActionPreference = "Stop"
$src = Join-Path $PSScriptRoot "splat_repair"
$plugins = Join-Path $env:USERPROFILE ".lichtfeld\plugins"
$dst = Join-Path $plugins "splat_repair"

if (-not (Test-Path (Join-Path $src "pyproject.toml"))) { throw "Plugin source not found: $src" }
New-Item -ItemType Directory -Force $plugins | Out-Null

if (Test-Path $dst) {
    $item = Get-Item $dst -Force
    if ($item.LinkType) {
        Write-Host "Removing existing link $dst"
        $item.Delete()
    } else {
        throw "$dst already exists and is a real folder. Remove or rename it first."
    }
}

if ($Copy) {
    Copy-Item -Recurse $src $dst -Exclude ".venv", "__pycache__"
    Write-Host "Copied to $dst"
} else {
    New-Item -ItemType Junction -Path $dst -Target $src | Out-Null
    Write-Host "Linked $dst -> $src"
}
Write-Host "Start LichtFeld Studio (or run lf.plugins.discover(); lf.plugins.load('splat_repair') in its Python console)."
