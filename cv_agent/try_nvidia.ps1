# AI review with NVIDIA's free vision model on PUBLIC dataset X-rays only (never patient files - NVIDIA's terms).
# Needs NVIDIA_API_KEY in .env and Docker Desktop. Takes dataset file names without .jpg:
#   .\cv_agent\try_nvidia.ps1 1-1-2 1031-1087-5213
$py = "C:\Users\pierre bassily\miniconda3\envs\endo\python.exe"
Push-Location $PSScriptRoot
try { & $py scripts/try_nvidia.py @args } finally { Pop-Location }
exit $LASTEXITCODE
