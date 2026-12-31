#Requires -Version 7
<#
.SYNOPSIS
  23:00 晚间 stale 补抓（独立计划任务 QuantUIDataStaleRetry，排在
  21:30 日更流水线之后 1.5 小时）：把流水线收尾时仍滞后/失败的批次再抓
  一遍，推进水位、消除 STALE；全量已对齐时为 no-op。

  2026-10-25 补：整晚没跑（关机/休眠错过 21:30）时，下一个触发点可能是周末，
  非交易日会被直接 skip，`--stale-only` 用"今天"做 trade_date 同样被 skip，
  于是整个交易日静默丢失（2026-10-23 就是这样丢的）。这里先探
  `cne status --datasets`，发现水位落后于上一个交易日时先
  `cne run catchup --trade-date <anchor>` 补齐，再补滞后项。
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Continue"
$RepoRoot = "D:\Quant\quant_ui"
$CneRoot  = Join-Path $RepoRoot "CNEquity"
$Cne      = Join-Path $RepoRoot ".venv\Scripts\cne.exe"
$Py       = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Config = Join-Path $CneRoot "configs\cnequity.quant_dataset.toml"
$LogDir = Join-Path $CneRoot "data\cnequity\logs"
$Stamp = Get-Date -Format "yyyyMMdd"
$LogFile = Join-Path $LogDir "stale-retry-$Stamp.log"
$null = New-Item -ItemType Directory -Force -Path $LogDir

function Write-Log([string]$Msg) {
    $line = "[$(Get-Date -Format 'HH:mm:ss')] $Msg"
    Write-Host $line
    try { [System.IO.File]::AppendAllText($LogFile, "$line`n", [System.Text.Encoding]::UTF8) } catch {}
}

Write-Log "==== stale retry start ===="

# ── 1) 探测：退出码非 0 表示有数据集落后上一个交易日（含"整晚没跑"）───────
$anchor = ""
$probeExit = 0
try {
    $probe = & $Cne status --datasets --config $Config 2>&1
    $probeExit = $LASTEXITCODE
    foreach ($line in $probe) {
        $text = $line.ToString()
        if ($text -match 'last trading day:\s*(\d{4}-\d{2}-\d{2})') {
            $anchor = $matches[1]
            break
        }
    }
} catch {
    Write-Log "probe failed: $($_.Exception.Message)"
}
Write-Log "probe exit=$probeExit anchor=$anchor"

$today = Get-Date -Format "yyyy-MM-dd"
$missed = ($probeExit -ne 0 -and $anchor -and $anchor -lt $today)

# 锁冲突是这里最常见的失败：21:30 主流水线还在跑（或开机补跑刚起来）时，
# `cne run` 共享 daily_ingestion 锁、**不排队**，直接以
# "Another daily group is still running" 退出。原实现只把它当成普通失败记一行就往下走，
# 于是 catchup 与 stale-only 双双 exit=1、当天数据静默缺失（2026-11-27 / 12-08 / 12-10 都这样）。
# 现在：锁冲突 → 短退避 60s 重试一次；仍冲突 → 明确记"跳过，交由下次触发点"，不假装跑过。
$LockPattern          = 'Another daily group is still running'
$LockWaitSec          = 60
$MaxAttempts          = 2

function Test-LockConflict([object]$Lines) {
    foreach ($l in @($Lines)) {
        if ($null -eq $l) { continue }
        if (([string]$l).IndexOf($LockPattern, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) { return $true }
    }
    return $false
}

# 跑一条 cne 命令，锁冲突时短退避重试；返回 @{ exit=..; locked=$true/$false; out=@(行) }
function Invoke-CneWithLockRetry([string[]]$CmdArgs, [string]$Label) {
    $attempt = 0
    $out = @()
    $exit = 0
    while ($attempt -lt $MaxAttempts) {
        $attempt++
        $out = @(& $Cne @CmdArgs 2>&1 | ForEach-Object { $_.ToString() })
        $exit = $LASTEXITCODE
        foreach ($l in $out) { Write-Log $l }
        if ($exit -eq 0) { return @{ exit = 0; locked = $false; attempts = $attempt } }
        if (-not (Test-LockConflict $out)) { return @{ exit = $exit; locked = $false; attempts = $attempt } }
        if ($attempt -ge $MaxAttempts) { break }
        Write-Log "$Label 撞上 ingestion 锁（第 $attempt 次），${LockWaitSec}s 后重试"
        Start-Sleep -Seconds $LockWaitSec
    }
    return @{ exit = $exit; locked = (Test-LockConflict $out); attempts = $attempt }
}

$catchResult = $null
if ($missed) {
    Write-Log "missed session $anchor — catchup core before stale-only"
    $catchResult = Invoke-CneWithLockRetry @("run", "catchup", "--trade-date", $anchor, "--config", $Config) "catchup"
    Write-Log "catchup exit=$($catchResult.exit) locked=$($catchResult.locked) attempts=$($catchResult.attempts)"
    if ($catchResult.locked) {
        Write-Log "catchup 跳过：ingestion 锁被占用（主流水线仍在跑），本轮不补 $anchor，交给下次触发点"
    }
}

# ── 2) stale-only：漏跑时把 trade_date 钉在 anchor（今天可能是周末会被 skip）──
$staleArgs = @("run", "daily", "--stale-only", "--config", $Config)
if ($missed) { $staleArgs += @("--trade-date", $anchor) }
$staleResult = Invoke-CneWithLockRetry $staleArgs "stale-only"
Write-Log "stale-only exit=$($staleResult.exit) locked=$($staleResult.locked) attempts=$($staleResult.attempts)"

# fund_nav 补抓成功后重建基金面板（fund_bars 数据源），否则 fund_bars 会
# 持续显示 STALE 直到次日 21:30 流水线才重建。
# 只在**本轮确实有滞后要补**时才重建：probeExit==0 表示全量已对齐，此时重建一份
# 1590 万行的 fund_panel 纯属浪费（实测约 60s + 几百 MB 内存），而它每晚都会白跑一次。
if ($probeExit -ne 0) {
    Write-Log "rebuild fund panel"
    & $Py -c 'import sys; sys.path.insert(0, "D:/Quant/quant_ui"); from core.updater import rebuild_fund_panel; rebuild_fund_panel()' 2>&1 | ForEach-Object { Write-Log $_.ToString() }
    Write-Log "rebuild fund panel exit=$LASTEXITCODE"
} else {
    Write-Log "rebuild fund panel skipped（全量已对齐，无需重建）"
}

# 顺带清理 staging（保留最近 2 天外的）
& $Cne clean --config $Config 2>&1 | ForEach-Object { Write-Log $_.ToString() }
Write-Log "clean exit=$LASTEXITCODE"
Write-Log "==== stale retry done ===="
