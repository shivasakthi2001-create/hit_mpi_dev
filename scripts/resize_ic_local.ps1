[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][int]$SourceN,
    [Parameter(Mandatory=$true)][int]$TargetN,
    [Parameter(Mandatory=$true)][string]$InputU,
    [Parameter(Mandatory=$true)][string]$InputV,
    [Parameter(Mandatory=$true)][string]$InputW,
    [string]$OutputDirectory='',
    [string]$Python='python',
    [ValidateRange(1,1024)][int]$Workers=1,
    [ValidateSet('cpu','cuda')][string]$Backend='cpu',
    [string]$CudaExecutable='',
    [string]$Matlab='matlab',
    [double]$Nu=0.001,
    [ValidateSet('none','x','y','z','xy','xz','yz','xyz','cubic')][string]$Symmetry='none',
    [ValidateSet('none','common')][string]$Normalisation='none',
    [switch]$NoUpdateRunConfig,
    [switch]$SkipReduction,
    [switch]$SkipPlots
)
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent $PSScriptRoot
if (-not $OutputDirectory) { $OutputDirectory=Join-Path $repo ("initial-conditions/resized_N{0}_{1}" -f $TargetN,(Get-Date -Format 'yyyyMMdd_HHmmss_fff')) }
if ($SkipReduction -and $Symmetry -ne 'none') { throw 'Symmetry requires reduction.' }
if ($Symmetry -eq 'none' -and $Normalisation -ne 'none') { throw 'Normalization requires symmetry.' }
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
    if ($Symmetry -ne 'none') {
        $symArgs=@('--symmetry','cubic')
        if ($Symmetry -ne 'cubic') { $symArgs=@('--symmetry','planes','--planes')+@($Symmetry.ToCharArray() | ForEach-Object { [string]$_ }) }
        & $Python (Join-Path $repo 'tools/reduced_ic.py') symmetry --input (Join-Path $out 'initial.projected-reduced.h5') --output (Join-Path $out 'initial.symmetric-reduced.h5') --normalisation $Normalisation @symArgs
        if ($LASTEXITCODE -ne 0) { throw 'Symmetry validation failed.' }
    }
    $pubArgs=@('--case',$out,'--repo',$repo,'--symmetry',$Symmetry,'--normalisation',$Normalisation)
    if ($NoUpdateRunConfig) { $pubArgs+='--no-update-config' }
    & $Python (Join-Path $repo 'tools/publish_prepared_ic.py') @pubArgs
    if ($LASTEXITCODE -ne 0) { throw 'Publication/configuration update failed; inspect case reports.' }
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
if (-not $SkipReduction) {
    $published=Get-Content -Raw (Join-Path $out 'published_ic.json') | ConvertFrom-Json
    Write-Output ('Published reduced input: '+$published.reduced_file)
    Write-Output ('Repository run.conf updated: '+$published.configuration_updated)
}
