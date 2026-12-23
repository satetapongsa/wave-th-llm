# เทรนฐานภาษาไทยของ Coral: tokenizer คลังคำ 32,000 + แปลงข้อมูล + pretrain บน Wikipedia ไทย
# ผลลัพธ์: tokenizer/thai_bpe_32k.json, data/base/, checkpoints/base/best.pt
param(
    [int]$From = 1,
    [int]$To = 3,
    [string]$Corpus = "data/raw/thwiki.txt",
    [int]$VocabSize = 32000,
    [int]$PretrainSteps = 12000,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
chcp 65001 > $null
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path -Parent $PSScriptRoot)

$Tok = "tokenizer/thai_bpe_32k.json"
$Data = "data/base"
$Base = "checkpoints/base"

function Invoke-Step([string]$Title, [string[]]$Arguments) {
    Write-Host ""
    Write-Host "==== $Title ====" -ForegroundColor Cyan
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "ขั้น '$Title' ล้มเหลว (exit $LASTEXITCODE)" }
}

if ($From -le 1 -and $To -ge 1) {
    Invoke-Step "1/3 เทรน tokenizer คลังคำ $VocabSize (CPU)" @("scripts/02_train_tokenizer.py", "--input", $Corpus,
        "--vocab-size", $VocabSize, "--max-mb", "8", "--out", $Tok, "--progress-dir", "checkpoints/tokenizer")
}
if ($From -le 2 -and $To -ge 2) {
    Invoke-Step "2/3 แปลงข้อความเป็น token (CPU)" @("scripts/03_prepare_data.py", "--input", $Corpus,
        "--tokenizer", $Tok, "--out-dir", $Data)
}
if ($From -le 3 -and $To -ge 3) {
    $preArgs = @("scripts/04_pretrain.py", "--preset", "base", "--tokenizer", $Tok, "--data-dir", $Data, "--out-dir", $Base,
             "--batch-size", "16", "--grad-accum", "4", "--max-steps", $PretrainSteps,
             "--eval-every", "500", "--save-every", "500", "--dropout", "0.0")
    if ($Resume) { $preArgs += @("--resume", "$Base/last.pt") }
    Invoke-Step "3/3 Pretrain ฐานภาษาไทย (GPU)" $preArgs
}
Write-Host "เสร็จถึงขั้น $To แล้ว" -ForegroundColor Green
