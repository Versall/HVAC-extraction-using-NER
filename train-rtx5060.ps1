[CmdletBinding()]
param(
    [ValidateRange(0,65535)][int]$Gpu=0,
    [ValidateRange(0,1024)][int]$Batch=0,
    [ValidateRange(0,65535)][int]$Accumulate=0,
    [int]$Epochs=5, [int]$SaveEvery=500, [int]$Patience=5,
    [int]$Threads=4, [double]$BertLR=0.00002, [double]$HeadLR=0.0001,
    [string]$Out='runs/rtx5060', [string]$Split='split.json',
    [string[]]$Documents, [switch]$Resume, [switch]$Check
)
$ErrorActionPreference='Stop'
$python=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) { throw 'Jalankan .\setup.ps1 terlebih dahulu.' }
$oldGpu = $env:CUDA_VISIBLE_DEVICES
Push-Location $PSScriptRoot
try {
    $env:CUDA_VISIBLE_DEVICES = "$Gpu"
    $probe = @"
import json, torch
info = dict(available=torch.cuda.is_available(), torch=str(torch.__version__))
if info["available"]:
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float32
    x = torch.ones((16, 16), device="cuda", dtype=dtype, requires_grad=True)
    (x @ x).float().mean().backward()
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    info.update(name=torch.cuda.get_device_name(), free=free//2**20,
                total=total//2**20, bf16=bf16)
print(json.dumps(info))
"@
    $result = $probe | & $python -
    if ($LASTEXITCODE -ne 0) { throw 'Uji operasi CUDA gagal. Periksa driver dan build PyTorch.' }
    $gpuInfo = $result | ConvertFrom-Json
    if ($gpuInfo.available) {
        Write-Host "GPU $Gpu $($gpuInfo.name) | VRAM $($gpuInfo.free)/$($gpuInfo.total) MiB free | BF16 $($gpuInfo.bf16)"
        if ($gpuInfo.name -notmatch 'RTX 5060') { Write-Warning 'GPU aktif bukan RTX 5060. Periksa -Gpu.' }
        if (!$Batch) {
            if ($gpuInfo.free -ge 6144 -and $gpuInfo.bf16) { $Batch=4 }
            elseif ($gpuInfo.free -ge 4096) { $Batch=2 }
            else { $Batch=1 }
        }
    } elseif ($Check) {
        Write-Warning "CUDA tidak tersedia (torch $($gpuInfo.torch)). Hanya memeriksa data di CPU."
        if (!$Batch) { $Batch=4 }
    } else {
        throw 'CUDA tidak tersedia. Periksa -Gpu, driver NVIDIA dan .\setup.ps1.'
    }
    if (!$Accumulate) {
        if (32 % $Batch -ne 0) { throw 'Tentukan -Accumulate untuk batch yang tidak membagi 32.' }
        $Accumulate = [int](32 / $Batch)
    }
    Write-Host "Batch $Batch x $Accumulate = $($Batch * $Accumulate) | Epochs $Epochs | Output $Out"
    $settings = @{
        Batch=$Batch; Accumulate=$Accumulate; Epochs=$Epochs; SaveEvery=$SaveEvery
        Patience=$Patience; Threads=$Threads; BertLR=$BertLR; HeadLR=$HeadLR
        Out=$Out; Split=$Split; Resume=$Resume; Check=$Check
    }
    if ($Documents) { $settings.Documents=$Documents }
    & .\train.ps1 @settings
    $code=$LASTEXITCODE
} finally {
    $env:CUDA_VISIBLE_DEVICES=$oldGpu
    Pop-Location
}
exit $code
