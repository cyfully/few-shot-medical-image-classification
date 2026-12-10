$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TECTONIC_CACHE_DIR = Join-Path $PSScriptRoot '.runtime/tex-cache'
$engine = Join-Path $PSScriptRoot '.runtime/tectonic/tectonic.exe'
Push-Location -LiteralPath 'paper'
try {
    & $engine --keep-logs 'main.tex'
    if ($LASTEXITCODE -ne 0) { throw 'CVPR paper build failed' }
} finally {
    Pop-Location
}
