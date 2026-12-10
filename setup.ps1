param([switch] $Include64, [ValidateSet('pathmnist', 'bloodmnist')] [string[]] $SupplementalDatasets = @('pathmnist', 'bloodmnist'))

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path '.runtime', 'data', 'paper' | Out-Null

function Fetch([string] $url, [string] $path) {
    if (Test-Path -LiteralPath $path) { return }
    $partial = "$path.partial"
    & curl.exe --fail --silent --show-error --location --retry 1 --connect-timeout 20 --speed-limit 5000 --speed-time 30 --max-time 450 $url -o $partial
    if ($LASTEXITCODE -ne 0 -and $path -eq 'data/pathmnist.npz') {
        & curl.exe --fail --silent --show-error --location --retry 1 --connect-timeout 20 --max-time 450 'https://huggingface.co/datasets/albertvillanova/medmnist-v2/resolve/main/data/pathmnist.npz?download=true' -o $partial
    }
    if ($LASTEXITCODE -ne 0 -and $path -match '(pathmnist|bloodmnist)_64\.npz$') {
        $file = [IO.Path]::GetFileName($path)
        $fallback = "https://zenodo.org/records/10519652/files/$file"
        & curl.exe --fail --silent --show-error --location --connect-timeout 20 --speed-limit 5000 --speed-time 30 --max-time 300 $fallback -o $partial
    }
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $url" }
    if ($path -eq 'data/pathmnist.npz' -and (Get-FileHash -LiteralPath $partial -Algorithm MD5).Hash -ne 'a8b06965200029087d5bd730944a56c1') {
        throw 'PathMNIST checksum mismatch'
    }
    Move-Item -LiteralPath $partial -Destination $path -Force
}

$resources = @(
    @('https://bootstrap.pypa.io/get-pip.py', '.runtime/get-pip.py'),
    @('https://zenodo.org/records/10519652/files/pathmnist.npz?download=1', 'data/pathmnist.npz'),
    @('https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1', 'data/bloodmnist.npz'),
    @('https://huggingface.co/Xenova/dinov2-small/resolve/c2bb04a/onnx/model.onnx?download=true', 'data/dinov2-small.onnx'),
    @('https://raw.githubusercontent.com/cvpr-org/author-kit/12909ae/cvpr.sty', 'paper/cvpr.sty'),
    @('https://raw.githubusercontent.com/cvpr-org/author-kit/12909ae/ieeenat_fullname.bst', 'paper/ieeenat_fullname.bst'),
    @('https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.16.9/tectonic-0.16.9-x86_64-pc-windows-msvc.zip', '.runtime/tectonic.zip')
)
if ($Include64) {
    foreach ($dataset in $SupplementalDatasets) {
        $file = "${dataset}_64.npz"
        $resources += ,@("https://zenodo.org/api/records/10519652/files/$file/content", "data/$file")
    }
}
$jobs = foreach ($resource in $resources) {
    Start-Job -ScriptBlock {
        param($cwd, $url, $path, $definition)
        Set-Location -LiteralPath $cwd
        $ErrorActionPreference = 'Stop'
        & ([scriptblock]::Create($definition)) $url $path
    } -ArgumentList $PWD.Path, $resource[0], $resource[1], ${function:Fetch}.ToString()
}

$python = '.runtime/python/python.exe'
try {
    if (-not (Test-Path -LiteralPath $python)) {
        Fetch 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip' '.runtime/python-embed.zip'
        Expand-Archive -LiteralPath '.runtime/python-embed.zip' -DestinationPath '.runtime/python' -Force
    }
    $pth = '.runtime/python/python312._pth'
    $pthLines = ((Get-Content -LiteralPath $pth) -replace '^#import site$', 'import site') -replace '^\.\./\.\.$', '..\..'
    if ('..\..' -notin $pthLines) { $pthLines += '..\..' }
    $pthLines | Set-Content -LiteralPath $pth -Encoding ASCII
    Wait-Job $jobs[0] | Out-Null
    Receive-Job $jobs[0] -Keep
    if (-not (Test-Path -LiteralPath '.runtime/python/Lib/site-packages/pip')) {
        & $python '.runtime/get-pip.py' --disable-pip-version-check --no-cache-dir
        if ($LASTEXITCODE -ne 0) { throw 'pip bootstrap failed' }
    }
    & $python -m pip install --disable-pip-version-check --no-cache-dir -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    Wait-Job $jobs | Out-Null
    Receive-Job $jobs
    if ($jobs.State -contains 'Failed') { throw 'One or more downloads failed' }
    foreach ($resource in $resources) {
        if (-not (Test-Path -LiteralPath $resource[1] -PathType Leaf)) {
            throw "Missing required download: $($resource[1])"
        }
    }
    Expand-Archive -LiteralPath '.runtime/tectonic.zip' -DestinationPath '.runtime/tectonic' -Force
} finally {
    $jobs | Remove-Job -Force
}
