param(
    [int]$Batch=2, [int]$Accumulate=16, [int]$Epochs=30,
    [int]$SaveEvery=1000, [int]$Patience=5, [int]$Threads=4,
    [double]$BertLR=0.00002, [double]$HeadLR=0.0001,
    [string]$Out='runs/baseline', [string]$Split='split.complete.json',
    [string[]]$Documents, [switch]$Resume, [switch]$Cpu, [switch]$Check
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$options = @('--batch',$Batch,'--accumulate',$Accumulate,'--epochs',$Epochs,
    '--save-every',$SaveEvery,'--patience',$Patience,'--threads',$Threads,
    '--bert-lr',$BertLR.ToString('R',[cultureinfo]::InvariantCulture),
    '--head-lr',$HeadLR.ToString('R',[cultureinfo]::InvariantCulture),
    '--out',$Out,'--split',$Split)
if ($Documents) { $options += '--documents'; $options += $Documents }
if ($Resume) { $options += '--resume' }
if ($Check) { $options += '--check' }
if ($Cpu) { $options += '--cpu' } elseif (!$Check) { $options += '--require-cuda' }
& .\.venv\Scripts\python.exe -m hvac train @options
exit $LASTEXITCODE
