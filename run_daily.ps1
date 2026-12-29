# Daily paper run (Windows). Run from anywhere; it switches to the project folder.
Set-Location $PSScriptRoot
.\.venv\Scripts\Activate.ps1
python -m scripts.fetch_data
if ($LASTEXITCODE -eq 0) { python -m goldquant run --config config/real.yaml }
