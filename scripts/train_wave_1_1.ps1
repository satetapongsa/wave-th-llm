# เทรน WAVE 1.1: คลังคำ 32,000 + pretrain ใหม่ + fine-tune ด้วยข้อมูลแชทชุดใหญ่ (เน้นคุยได้)
# เก็บแยกจาก 1.0 ทั้งหมด: tokenizer/thai_bpe_32k.json, data/v1_1/, checkpoints/pretrain-1.1, checkpoints/chat-1.1
# ใช้:   .\scripts\train_wave_1_1.ps1             เริ่มตั้งแต่ต้น
#        .\scripts\train_wave_1_1.ps1 -From 3     ข้ามขั้นที่ทำแล้ว (1=tokenizer 2=แปลงข้อมูล 3=pretrain 4=แชท)
#        .\scripts\train_wave_1_1.ps1 -From 3 -Resume   pretrain ต่อจาก last.pt
#        .\scripts\train_wave_1_1.ps1 -To 2      เตรียมข้อมูลอย่างเดียว (ใช้ CPU ไม่ยุ่งกับ GPU)
# ดูผลแบบสดในอีกแท็บ: python scripts/monitor.py
param(
    [int]$From = 1,
    [int]$To = 4,
    [string]$Corpus = "data/raw/thwiki.txt",
    [int]$VocabSize = 32000,
    [int]$PretrainSteps = 12000,
    [int]$ChatSteps = 4000,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
chcp 65001 > $null
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path -Parent $PSScriptRoot)

$Tok = "tokenizer/thai_bpe_32k.json"
$Data = "data/v1_1"
$Pre = "checkpoints/pretrain-1.1"
$Chat = "checkpoints/chat-1.1"

function Invoke-Step([string]$Title, [string[]]$Arguments) {
    Write-Host ""
    Write-Host "==== $Title ====" -ForegroundColor Cyan
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "ขั้น '$Title' ล้มเหลว (exit $LASTEXITCODE)" }
}

if ($From -le 1 -and $To -ge 1) {
    Invoke-Step "1/4 เทรน tokenizer คลังคำ $VocabSize (CPU)" @("scripts/02_train_tokenizer.py", "--input", $Corpus,
        "--vocab-size", $VocabSize, "--max-mb", "8", "--out", $Tok, "--progress-dir", "checkpoints/tokenizer-1.1")
}
if ($From -le 2 -and $To -ge 2) {
    Invoke-Step "2/4 แปลงข้อความเป็น token (CPU หลาย core)" @("scripts/03_prepare_data.py", "--input", $Corpus,
        "--tokenizer", $Tok, "--out-dir", $Data)
}
if ($From -le 3 -and $To -ge 3) {
    $preArgs = @("scripts/04_pretrain.py", "--preset", "base", "--tokenizer", $Tok, "--data-dir", $Data, "--out-dir", $Pre,
             "--batch-size", "16", "--grad-accum", "4", "--max-steps", $PretrainSteps,
             "--eval-every", "500", "--save-every", "500", "--dropout", "0.0")
    if ($Resume) { $preArgs += @("--resume", "$Pre/last.pt") }
    Invoke-Step "3/4 Pretrain WAVE 1.1 (GPU)" $preArgs
}
if ($From -le 4 -and $To -ge 4) {
    Invoke-Step "4/4 สร้างข้อมูลแชท WAVE 1.1" @("scripts/gen_chat_data.py")
    Invoke-Step "4/4 Fine-tune WAVE 1.1 (GPU)" @("scripts/05_finetune_chat.py", "--base", "$Pre/best.pt",
        "--tokenizer", $Tok, "--data", "data/chat_v1_1.jsonl", "--out-dir", $Chat, "--model-version", "1.1",
        "--max-steps", $ChatSteps, "--lr", "2e-4", "--batch-size", "32", "--eval-every", "250", "--val-ratio", "0.02")
}

if ($To -lt 4) { Write-Host "เสร็จถึงขั้น $To แล้ว" -ForegroundColor Green; exit 0 }
Write-Host ""
Write-Host "WAVE 1.1 เสร็จแล้ว! คุยได้ด้วย: python scripts/06_chat.py --model $Chat/best.pt --tokenizer $Tok" -ForegroundColor Green
