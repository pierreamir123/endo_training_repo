# Evaluate a PRNet checkpoint. Defaults: runs/best.pt (latest real run), test split.
# Usage:
#   .\segmentation_model\eval.ps1 --save-overlays 6
#   .\segmentation_model\eval.ps1 --wandb online
#   .\segmentation_model\eval.ps1 --ckpt segmentation_model\runs\prnet-xxx\last.pt --split val
$ErrorActionPreference = "Stop"
$py = "C:\Users\pierre bassily\miniconda3\envs\endo\python.exe"
$a = @($args)
if ($a -notcontains "--ckpt") {
    $ck = "$PSScriptRoot\runs\best.pt"  # not "newest": that would pick up smoke runs
    if (-not (Test-Path $ck)) { throw "no runs/best.pt - train first or pass --ckpt" }
    $a += @("--ckpt", $ck)
}
& $py "$PSScriptRoot\eval.py" @a
exit $LASTEXITCODE
