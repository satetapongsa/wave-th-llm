# เทรน Coral รุ่นถัดไป (ค่าย WAVE): fine-tune แชทภาษาไทยต่อยอดจากรุ่นก่อนหน้า
# ตัวอย่างรุ่นถัดไป:  .\scripts\train_coral.ps1 -Version 1.3 -Base checkpoints/coral-1.2/best.pt
param(
    [string]$Version = "1.3",
    [string]$Base = "checkpoints/coral-1.2/best.pt",
    [int]$Steps = 5000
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

Invoke-Step "1/2 สร้างข้อมูลแชท Coral $Version" @("scripts/gen_chat_data.py")
Invoke-Step "2/2 Fine-tune Coral $Version (GPU)" @("scripts/05_finetune_chat.py", "--base", $Base,
    "--data", "data/chat_coral.jsonl", "--out-dir", "checkpoints/coral-$Version",
    "--model-version", $Version, "--max-steps", $Steps, "--lr", "1.5e-4", "--batch-size", "32", "--eval-every", "250", "--val-ratio", "0.02")

Write-Host ""
Write-Host "Coral $Version เสร็จแล้ว" -ForegroundColor Green
