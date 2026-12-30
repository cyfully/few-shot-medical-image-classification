$ErrorActionPreference='Stop'
$dir=New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot '.runtime\qwen')
function Get-VerifiedVlmFile([string]$Name,[string]$Source,[string]$Hash) {
    $path=Join-Path $dir.FullName $Name
    if (Test-Path -LiteralPath $path) {
        if ((Get-FileHash -LiteralPath $path).Hash -eq $Hash) {return}
        throw "Unexpected digest for $Name. Preserve and inspect the existing file."
    }
    $part="$path.download"
    & curl.exe -fSL --retry 3 --connect-timeout 20 --speed-limit 8192 --speed-time 90 -C - $Source -o $part
    if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $part).Hash -ne $Hash) {
        throw "Incomplete or unverified $Name"
    }
    Move-Item -LiteralPath $part -Destination $path
}
$repo='https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503'
$model='Qwen3VL-2B-Instruct-Q4_K_M.gguf'
$vision='mmproj-Qwen3VL-2B-Instruct-F16.gguf'
Get-VerifiedVlmFile $model "$repo/$model" '089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae'
Get-VerifiedVlmFile $vision "$repo/$vision" 'c3d5afbef5287953acd57b4043d2269456e5761a4eaccb3b71b062996970aea5'
$download='https://github.com/ggml-org/llama.cpp/releases/download/b13368'
Get-VerifiedVlmFile 'cuda.zip' "$download/llama-b13368-bin-win-cuda-12.4-x64.zip" '3295675782a69300436556f588fc56c3bd09200c6c9a259aca1114c0bcd56654'
Get-VerifiedVlmFile 'cudart.zip' "$download/cudart-llama-bin-win-cuda-12.4-x64.zip" '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6'
$bin=Join-Path $dir.FullName 'cuda'
if (-not (Test-Path -LiteralPath (Join-Path $bin 'llama-server.exe')) -or -not (Test-Path -LiteralPath (Join-Path $bin 'cublas64_12.dll'))) {
    foreach ($name in 'cuda.zip','cudart.zip') {
        Expand-Archive -LiteralPath (Join-Path $dir.FullName $name) -DestinationPath $bin -Force
    }
}
Write-Output 'Qwen3-VL and llama.cpp files ready.'
