param(
    [string]$Checkpoint='runs/rtx5060/best.pt',
    [ValidateSet('train','validation','train-validation','test','all')][string]$Partition='test',
    [int]$Batch=4, [string]$Out, [string]$Split, [switch]$Cpu
)
Set-Location $PSScriptRoot
$options=@('--checkpoint',$Checkpoint,'--partition',$Partition.ToLowerInvariant(),'--batch',$Batch)
if ($Out) { $options += @('--out',$Out) }
if ($Split) { $options += @('--split',$Split) }
if ($Cpu) { $options += '--cpu' }
& .\.venv\Scripts\python.exe -m hvac.evaluate @options
exit $LASTEXITCODE
