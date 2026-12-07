[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][int]$SourceN,
    [Parameter(Mandatory=$true)][int]$TargetN,
    [Parameter(Mandatory=$true)][string]$InputU,
    [Parameter(Mandatory=$true)][string]$InputV,
    [Parameter(Mandatory=$true)][string]$InputW,
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [string]$Python='python',
    [ValidateRange(1,1024)][int]$Workers=1,
    [ValidateSet('cpu','cuda')][string]$Backend='cpu',
    [string]$CudaExecutable='',
    [string]$Matlab='matlab',
    [double]$Nu=0.001,
    [switch]$SkipReduction,
    [switch]$SkipPlots
)
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent $PSScriptRoot
if ($SourceN -lt 8 -or $TargetN -lt 8 -or $SourceN % 2 -or $TargetN % 2) { throw 'Require even grids >= 8.' }
if (([double]::IsNaN($Nu) -or [double]::IsInfinity($Nu)) -or $Nu -le 0) { throw 'Nu must be finite and positive.' }
$inputs=@($InputU,$InputV,$InputW) | ForEach-Object { (Resolve-Path -LiteralPath $_).ProviderPath }
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Use a new output directory; existing cases are never overwritten.' }
$null=Get-Command $Python -ErrorAction Stop
if (-not $SkipPlots) { $null=Get-Command $Matlab -ErrorAction Stop }
if ($Backend -eq 'cuda') {
    if (-not $CudaExecutable) { throw 'CUDA needs -CudaExecutable pointing to a compiled crop_sergio_ic.' }
    $null=Get-Command $CudaExecutable -ErrorAction Stop
}
& $Python -c 'import numpy, h5py'
if ($LASTEXITCODE -ne 0) { throw 'Python requires numpy and h5py.' }
$out=(New-Item -ItemType Directory -Path $OutputDirectory).FullName
$outputs=@('U','V','W') | ForEach-Object { Join-Path $out "ISO${TargetN}$_.cropped.h5" }
$argsResize=@($SourceN,$TargetN)+$inputs+$outputs
if ($Backend -eq 'cuda') {
    & $CudaExecutable @argsResize
    if ($LASTEXITCODE -ne 0) { throw 'CUDA resizing failed.' }
    $argsResize+=@('--validate-only')
}
$argsResize+=@('--workers',$Workers,'--report',(Join-Path $out 'resize_validation.json'))
& $Python (Join-Path $repo 'tools/spectral_resize.py') @argsResize
if ($LASTEXITCODE -ne 0) { throw 'Resize/validation failed. Do not use partial outputs.' }
if (-not $SkipReduction) {
    & $Python (Join-Path $repo 'tools/cpu_project_ic.py') @outputs --output-dir $out --nu $Nu --workers $Workers
    if ($LASTEXITCODE -ne 0) { throw 'CPU projection/reduced validation failed. See reports before using outputs.' }
}
if (-not $SkipPlots) {
    $oldCase=$env:HIT_IC_CASE; $oldRoot=$env:HIT_IC_MATLAB_ROOT
    try {
        $env:HIT_IC_CASE=$out
        $env:HIT_IC_MATLAB_ROOT=Join-Path $repo 'tools/matlab/iccheck'
        & $Matlab -batch "addpath(getenv('HIT_IC_MATLAB_ROOT')); run_prepared_ic(getenv('HIT_IC_CASE'));"
        if ($LASTEXITCODE -ne 0) { throw 'Resizing passed, but MATLAB plotting failed; rerun run_prepared_ic on this folder.' }
    } finally { $env:HIT_IC_CASE=$oldCase; $env:HIT_IC_MATLAB_ROOT=$oldRoot }
}
Write-Output "Validated full spectral triplet: $out"
if (-not $SkipReduction) { Write-Output 'CPU projected reduced file: initial.projected-reduced.h5 (GPU regression pending)' }
