# เทรน WAVE 1.1: ต่อยอดจาก pretrain ของ 1.0 แล้ว fine-tune ด้วยข้อมูลแชทชุดใหญ่ (เน้นคุยได้)
# ต้องมี checkpoints/pretrain/best.pt ก่อน (จากการเทรน 1.0)
# ใช้:   .\scripts\train_wave_1_1.ps1
# ดูผลแบบสดในอีกแท็บ: python scripts/monitor.py
param(
    [string]$Base = "checkpoints/pretrain/best.pt",
    [int]$Steps = 4000,
    [string]$LearningRate = "2e-4"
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

if (-not (Test-Path $Base)) { throw "ไม่พบ $Base ต้องเทรน pretrain ของ WAVE 1.0 ให้เสร็จก่อน" }

Invoke-Step "1/2 สร้างข้อมูลแชท WAVE 1.1" @("scripts/gen_chat_data.py")
Invoke-Step "2/2 Fine-tune WAVE 1.1 (GPU)" @("scripts/05_finetune_chat.py", "--base", $Base,
    "--data", "data/chat_v1_1.jsonl", "--out-dir", "checkpoints/chat-1.1", "--model-version", "1.1",
    "--max-steps", $Steps, "--lr", $LearningRate, "--batch-size", "32", "--eval-every", "250", "--val-ratio", "0.02")

Write-Host ""
Write-Host "WAVE 1.1 เสร็จแล้ว! คุยได้ด้วย: python scripts/06_chat.py --model checkpoints/chat-1.1/best.pt" -ForegroundColor Green
