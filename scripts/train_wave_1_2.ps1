# เทรน WAVE 1.2: ภาษาไทยกันเอง เข้าใจคำพิมพ์ผิด/ภาษาวัยรุ่น คุยต่อกันหลายรอบ (ไม่มีคณิตศาสตร์)
# ต่อยอดจาก WAVE 1.1 แชท (คลังคำ 32,000) ใช้เวลาราว 20-25 นาทีบน RTX 5050
# ใช้:   .\scripts\train_wave_1_2.ps1
# ดูผล: python scripts/web.py แล้วเปิดแท็บ "ดูการเทรน"
param([int]$Steps = 5000)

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

Invoke-Step "1/2 สร้างข้อมูลแชท Coral 1.2" @("scripts/gen_chat_data_1_2.py")
Invoke-Step "2/2 Fine-tune Coral 1.2 (GPU)" @("scripts/05_finetune_chat.py", "--base", "checkpoints/chat-1.1/best.pt",
    "--tokenizer", "tokenizer/thai_bpe_32k.json", "--data", "data/chat_v1_2.jsonl", "--out-dir", "checkpoints/chat-1.2",
    "--model-version", "1.2", "--max-steps", $Steps, "--lr", "1.5e-4", "--batch-size", "32", "--eval-every", "250", "--val-ratio", "0.02")

Write-Host ""
Write-Host "Coral 1.2 เสร็จแล้ว! คุยได้ที่หน้าเว็บ: python scripts/web.py" -ForegroundColor Green
