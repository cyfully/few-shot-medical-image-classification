param(
    [Parameter(Mandatory)] [ValidateSet('bloodmnist', 'pathmnist')] [string] $Dataset,
    [ValidateSet(28, 64, 128)] [int] $NativeSize = 64,
    [int] $PoolSize = -1,
    [int[]] $Shots = @(5, 10, 20),
    [ValidateSet('auto', 'cpu', 'directml')] [string] $Provider = 'auto',
    [switch] $SupervisedOnly
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = '.runtime/python/python.exe'
$specialist = @{bloodmnist = 'dinobloom'; pathmnist = 'phikon'}[$Dataset]
foreach ($encoder in @('dinov2', $specialist)) {
    $batchSize = if ($encoder -eq 'phikon') {24} else {32}
    & $python -u sota_features.py --dataset $Dataset --encoder $encoder --native-size $NativeSize --pool-size $PoolSize --batch-size $batchSize --provider $Provider
    if ($LASTEXITCODE -ne 0) { throw "Feature extraction failed for $encoder" }
}
$arguments = @('-u', 'sota_benchmark.py', '--dataset', $Dataset, '--native-size', $NativeSize,
               '--pool-size', $PoolSize, '--shots') + $Shots
if ($SupervisedOnly) { $arguments += '--supervised-only' }
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed' }
