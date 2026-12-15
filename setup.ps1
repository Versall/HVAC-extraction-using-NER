param([switch]$Cpu)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
uv sync --frozen --python 3.12
if ($LASTEXITCODE) { exit $LASTEXITCODE }
if (!$Cpu) {
    uv pip install --torch-backend auto --reinstall-package torch 'torch==2.15.0'
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & .\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(),torch.cuda.is_bf16_supported())"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
exit $LASTEXITCODE
