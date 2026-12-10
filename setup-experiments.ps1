param([switch] $Path128)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path 'data', '.runtime', '.runtime/wheels' | Out-Null

$record = 'https://zenodo.org/api/records/10519652/files'
$webRecord = 'https://zenodo.org/records/10519652/files'
$downloads = @(
    @('data/dinobloom-small.safetensors', 'SHA256', 'a7aa4f35e0fdc34c1ce25962db2511df895a96201f2cebe19dd3b3539ab93b26', 'https://huggingface.co/1aurent/vit_small_patch14_224.dinobloom/resolve/5e74787/model.safetensors?download=true'),
    @('data/phikon-v2.safetensors', 'SHA256', '261ae680fa699b3b951597fd57aa19c02ef735805acb104b93af69b36d928569', 'https://huggingface.co/owkin/phikon-v2/resolve/3e8e849/model.safetensors?download=true'),
    @('data/bloodmnist_128.npz', 'MD5', 'adace1e0ed228fccda1f39692059dd4c', "$record/bloodmnist_128.npz/content", "$webRecord/bloodmnist_128.npz?download=1"),
    @('data/pathmnist_64.npz', 'MD5', '55aa9c1e0525abe5a6b9d8343a507616', "$record/pathmnist_64.npz/content", "$webRecord/pathmnist_64.npz?download=1")
)
if ($Path128) {
    $downloads += ,@('data/pathmnist_128.npz', 'MD5', 'ac42d08fb904d92c244187169d1fd1d9', "$record/pathmnist_128.npz/content", "$webRecord/pathmnist_128.npz?download=1")
}

$jobs = foreach ($job in $downloads) {
    Start-Job -Name ([IO.Path]::GetFileName($job[0])) -ArgumentList $PWD.Path, $job -ScriptBlock {
        param($cwd, $source)
        Set-Location -LiteralPath $cwd
        $path, $algorithm, $checksum, $urls = $source
        if (Test-Path -LiteralPath $path) {
            if ((Get-FileHash -LiteralPath $path -Algorithm $algorithm).Hash -ne $checksum) {
                throw "Checksum mismatch: $path"
            }
            Write-Output "Verified $path"
            return
        }
        $tempFile = "$path.experiment-partial"
        foreach ($url in $urls) {
            for ($attempt = 0; $attempt -lt 6; $attempt++) {
                $ErrorActionPreference = 'Continue'
                & curl.exe --fail --silent --show-error --location --continue-at - --connect-timeout 20 --speed-limit 5000 --speed-time 30 --max-time 150 $url -o $tempFile
                $curlStatus = $LASTEXITCODE
                $ErrorActionPreference = 'Stop'
                if ($curlStatus -eq 0 -and (Get-FileHash -LiteralPath $tempFile -Algorithm $algorithm).Hash -eq $checksum) {
                    Move-Item -LiteralPath $tempFile -Destination $path -Force
                    Write-Output "Downloaded and verified $path"
                    return
                }
                if ($curlStatus -in @(0, 33, 36)) {
                    if (Test-Path -LiteralPath $tempFile) {
                        Move-Item -LiteralPath $tempFile -Destination "$tempFile.retry-$(Get-Date -Format 'HHmmssfff')"
                    }
                }
            }
        }
        throw "Unable to download a complete, verified copy of $path"
    }
}

try {
    $python = '.runtime/python/python.exe'
    & $python -m pip download --disable-pip-version-check --no-cache-dir --dest '.runtime/wheels' --no-deps 'onnxruntime-directml==1.22.0' 'safetensors==0.5.3'
    if ($LASTEXITCODE -ne 0) { throw 'Could not download experiment wheels' }
    $wheels = @{
        'onnxruntime_directml-1.22.0-cp312-cp312-win_amd64.whl' = 'f8fc1a48b7fb134e34f8f138719a27d1bf6895611728b593fd86bc7c05b848a1'
        'safetensors-0.5.3-cp38-abi3-win_amd64.whl' = '836cbbc320b47e80acd40e44c8682db0e8ad7123209f69b093def21ec7cafd11'
    }
    foreach ($name in $wheels.Keys) {
        $wheel = Join-Path '.runtime/wheels' $name
        if ((Get-FileHash -LiteralPath $wheel -Algorithm SHA256).Hash -ne $wheels[$name]) { throw "Wheel failed integrity check: $wheel" }
        & $python -m zipfile -e $wheel '.runtime/experiment-packages'
        if ($LASTEXITCODE -ne 0) { throw "Unable to extract $wheel" }
    }
    $jobs | Wait-Job | Out-Null
    $jobs | Receive-Job -ErrorAction Continue
    foreach ($entry in $downloads) {
        if (-not (Test-Path -LiteralPath $entry[0])) { throw "Still missing: $($entry[0])" }
    }
} finally {
    $jobs | Remove-Job -Force
}
