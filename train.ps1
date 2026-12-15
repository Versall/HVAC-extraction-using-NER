param([int]$Batch=8,[int]$Epochs=30,[string]$Out='runs/baseline')
Set-Location $PSScriptRoot
$options = @('--require-cuda','--batch',$Batch,'--epochs',$Epochs,'--out',$Out)

& .\.venv\Scripts\python.exe -m hvac train @options
exit $LASTEXITCODE
