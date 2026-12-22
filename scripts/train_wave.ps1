# เทรน WAVE ทุกขั้นต่อกันในคำสั่งเดียว (รันในเครื่อง ใช้ GPU)
# ใช้:   .\scripts\train_wave.ps1            เริ่มตั้งแต่ขั้นที่ 2
#        .\scripts\train_wave.ps1 -From 4    เริ่มที่ขั้น pretrain (ข้ามขั้นที่ทำแล้ว)
#        .\scripts\train_wave.ps1 -Resume    pretrain ต่อจาก checkpoints/pretrain/last.pt
# ดูผลแบบสดในอีกแท็บ: python scripts/monitor.py
param(
    [int]$From = 2,
    [string]$Corpus = "data/raw/thwiki.txt",
    [int]$VocabSize = 16000,
    [string]$Preset = "base",
    [int]$PretrainSteps = 12000,
    [int]$ChatSteps = 3000,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
chcp 65001 > $null
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Step([string]$Title, [string[]]$Arguments) {
    Write-Host ""
    Write-Host "==== $Title ====" -ForegroundColor Cyan
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "ขั้น '$Title' ล้มเหลว (exit $LASTEXITCODE)" }
}

if ($From -le 2) {
    Invoke-Step "2/6 เทรน tokenizer (CPU)" @("scripts/02_train_tokenizer.py", "--input", $Corpus, "--vocab-size", $VocabSize, "--max-mb", "20")
}
if ($From -le 3) {
    Invoke-Step "3/6 แปลงข้อความเป็น token (CPU หลาย core)" @("scripts/03_prepare_data.py", "--input", $Corpus)
}
if ($From -le 4) {
    $pre = @("scripts/04_pretrain.py", "--preset", $Preset, "--batch-size", "16", "--grad-accum", "4",
             "--max-steps", $PretrainSteps, "--eval-every", "500", "--save-every", "500", "--dropout", "0.0")
    if ($Resume) { $pre += @("--resume", "checkpoints/pretrain/last.pt") }
    Invoke-Step "4/6 Pretrain (GPU)" $pre
}
if ($From -le 5) {
    Invoke-Step "5/6 สร้างโจทย์คณิตศาสตร์" @("scripts/gen_math_data.py", "--n", "50000")
    Invoke-Step "5/6 Fine-tune แชท + คณิตศาสตร์ (GPU)" @("scripts/05_finetune_chat.py", "--base", "checkpoints/pretrain/best.pt",
        "--data", "data/sample/chat_th.jsonl", "data/math_th.jsonl", "--max-steps", $ChatSteps, "--batch-size", "32", "--eval-every", "250")
}
Write-Host ""
Write-Host "เสร็จทุกขั้น! คุยกับ WAVE ได้ด้วย: python scripts/06_chat.py" -ForegroundColor Green
