# Run from the project root on the PC with the evaluation results.
[CmdletBinding()]
param(
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')]
    [string]$Run='rtx5060_batch96',
    [switch]$Push
)
$ErrorActionPreference='Stop'
$branch='evaluation-results'
$root=(Resolve-Path -LiteralPath .).Path
$prefix="runs/$Run/evaluation"
$folder=Join-Path $root $prefix
$names=@('metrics.json','metrics.csv','entity_confusion.csv','entity_confusion.png',
         'token_confusion.csv','token_confusion.png','training_loss.png','validation_f1.png')
function Invoke-ReportGit {
    & git @args
    if ($LASTEXITCODE -ne 0) { throw "Git gagal ($LASTEXITCODE)." }
}
if (!(Test-Path -LiteralPath $folder -PathType Container)) { throw "Folder tidak ditemukan: $folder" }
if ($env:GIT_INDEX_FILE -or $env:GIT_DIR -or $env:GIT_WORK_TREE) { throw 'Gunakan terminal Git biasa tanpa override index atau worktree.' }
$files=@(Get-ChildItem -LiteralPath $folder -Recurse -File | Where-Object { $_.Name -cin $names })
if (!$files.Count) { throw 'Tidak ada laporan evaluasi yang sesuai.' }
$url=Invoke-ReportGit remote get-url --push origin
$idx=Join-Path ([IO.Path]::GetTempPath()) ("eval-"+[guid]::NewGuid().ToString('N'))
try {
    $env:GIT_INDEX_FILE=$idx
    $ref="refs/heads/$branch"
    $exists=Invoke-ReportGit ls-remote --heads $url $ref
    $parents=@()
    if ($exists) {
        Invoke-ReportGit fetch --no-tags --no-write-fetch-head $url "$ref"
        $base=($exists -split '\s+')[0]
        Invoke-ReportGit read-tree $base
        $parents=@('-p',$base)
    } else {
        Invoke-ReportGit read-tree --empty
        $base=Invoke-ReportGit write-tree
    }
    foreach ($file in $files) {
        if ($file.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Link ditolak: $file" }
        $path=$file.FullName.Substring($root.Length+1).Replace('\','/')
        $oid=Invoke-ReportGit hash-object -w --no-filters -- $file.FullName
        Invoke-ReportGit update-index --add --cacheinfo "100644,$oid,$path"
    }
    $tree=Invoke-ReportGit write-tree
    $changes=Invoke-ReportGit diff --name-status $base $tree
    if (!$changes) { Write-Host 'Tidak ada hasil evaluasi baru atau berubah.'; return }
    Write-Host "Branch tujuan: $branch"
    $changes
    if (!$Push) { Write-Host 'Pratinjau saja. Tambahkan -Push untuk mengirim.'; return }
    $commit=Invoke-ReportGit commit-tree $tree @parents -m "Update evaluation reports for $Run"
    Invoke-ReportGit push origin "$($commit):$ref"
    Write-Host "Berhasil: $commit"
} finally {
    $env:GIT_INDEX_FILE=$null
    foreach ($path in @($idx,"$idx.lock")) {
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Force }
    }
}
