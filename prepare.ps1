param([string]$Source='data/raw',[string]$Extraction='data/new_extracted')
Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe -m hvac extract --input $Source --out $Extraction
exit $LASTEXITCODE
