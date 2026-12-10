#Requires -Version 7
<#
.SYNOPSIS
  CNE 数据湖每日流水线（Windows / PowerShell 版）。
  功能：
    1. 弹出现代化半透明暗色进度卡片看板（自动隐藏控制台黑框）
    2. 按 wave 依赖顺序依次执行 cne run daily（实时推送进度条与步骤）
    3. ETF/场外基金/指数刷新
    4. stale 补抓（可选）
    5. health check（audit + status）与 meta 备份、staging 清理
    6. 跑完后展示清晰直观的数据集对账清单（包含各数据集行数、耗时、状态）
    7. 任务完成常驻卡片，待用户确认后关闭退出（不再闪退）

.PARAMETER TradeDate
  指定交易日补跑，格式 YYYY-MM-DD，默认 today。

.PARAMETER NoGui
  强制纯命令行/无图形模式（禁用 WPF 进度看板）。

.PARAMETER NoStaleRetry
  跳过 stale 补抓环节。

.PARAMETER NoBackup
  跳过 meta 备份。

.PARAMETER Quiet
  传给 cne run daily --quiet，只输出 WARNING 及以上。

.PARAMETER SkipClean
  跳过 staging 清理。

.PARAMETER SkipEtfFund
  跳过 ETF/基金/指数刷新（refresh_data.py）。**注意：只是省一次抓取，不是让面板烂掉**
  —— 若 data/etf/etf_panel.parquet 已滞后超过 5 个日历日，仍会强制刷新并写日志
  （2026-12-03：面板自 10-26 静默停了 38 天，看板那格永远"排队等待中"）。

.PARAMETER AutoCloseMinutes
  完成汇总展示后自动关闭卡片的分钟数（默认 30，0 = 永不自动关）。
  无人值守时没人点"确定关闭"，ShowDialog 会一直阻塞，计划任务停在 Running，
  把次日 21:30 的触发挡在"任务已在运行"外面（2026-11-16 实测卡了 72 分钟）。
#>
[CmdletBinding()]
param(
    [string]$TradeDate = "",
    [string]$StatusFile = "",
    [switch]$NoGui,
    [switch]$NoStaleRetry,
    [switch]$NoBackup,
    [switch]$Quiet,
    [switch]$SkipClean,
    [switch]$SkipEtfFund,
    [switch]$SkipHealth,
    [int]$AutoCloseMinutes = 30
)

$ErrorActionPreference = "Stop"

# ── 代理健康探测与自愈（防止死代理 10061 拖死流水线）─────────────────
try {
    $proxyEnv = $env:HTTP_PROXY ?? $env:HTTPS_PROXY ?? $env:ALL_PROXY
    if ($proxyEnv -and $proxyEnv -match "127\.0\.0\.1:(\d+)") {
        $pPort = [int]$matches[1]
        $tcp = [System.Net.Sockets.TcpClient]::new()
        $ar = $tcp.BeginConnect("127.0.0.1", $pPort, $null, $null)
        $wh = $ar.AsyncWaitHandle.WaitOne(500)
        if (-not $wh -or -not $tcp.Connected) {
            # 代理端口无法建立连接，清除环境变量强制直连，防止批处理全部因 10061 拒绝退出
            $env:HTTP_PROXY = ""
            $env:HTTPS_PROXY = ""
            $env:ALL_PROXY = ""
        }
        $tcp.Dispose()
    }
} catch {}

# ── 路径常量 ──────────────────────────────────────────────────────────
$RepoRoot   = "D:\Quant\quant_ui"
$CneRoot    = Join-Path $RepoRoot "CNEquity"
$Cne        = Join-Path $RepoRoot ".venv\Scripts\cne.exe"
$Config     = Join-Path $CneRoot "configs\cnequity.quant_dataset.toml"
$LogDir     = Join-Path $CneRoot "data\cnequity\logs"
$BackupDir  = Join-Path $CneRoot "data\cnequity\backups"
$Py         = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$RefreshData= Join-Path $RepoRoot "scripts\refresh_data.py"
$GuiModule  = Join-Path $PSScriptRoot "CneDailyGui.psm1"

# 预置步骤清单：CLI worker（-NoGui 子进程）也必须加载。GUI 模块含 WPF 不便在子进程导入，
# 而没有这份清单，波次失败时无法把受阻数据集标记进对账清单——
# 2026-10-08 看板报"存在失败项"却一个名字都不点、清单全空，即此因。
$StepsData = Join-Path $PSScriptRoot "CneDailySteps.ps1"
if ((-not $Global:CnePredefinedSteps) -and (Test-Path $StepsData)) { . $StepsData }

# 额外日志（终端已有实时输出，此文件做留底）
$Stamp   = Get-Date -Format "yyyyMMdd"
$LogFile = Join-Path $LogDir "daily-$Stamp.log"

$null = New-Item -ItemType Directory -Force -Path $LogDir
$null = New-Item -ItemType Directory -Force -Path $BackupDir

# ── 环境变量 ──────────────────────────────────────────────────────────
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

# ── Win32 控制台隐藏支持 ───────────────────────────────────────────────
try {
    Add-Type -Name WinUtil -Namespace Cne -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("Kernel32.dll")]
public static extern IntPtr GetConsoleWindow();

[System.Runtime.InteropServices.DllImport("user32.dll")]
public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
"@ -ErrorAction SilentlyContinue
} catch {}

# ── 配置 ──────────────────────────────────────────────────────────────
$WaveList      = @("core", "fundamentals", "capital", "macro_risk", "signals", "research")
$GateWaves     = @("core")
$SoftFailOk    = $true
$StaleRetry    = -not $NoStaleRetry
# 阶段 8 补抓的重试策略（2026-12-10 重写）。
# 原来只有 `$StaleDelaySec = 1800`：stale 探测一旦非 0，就**无条件睡 30 分钟**再重试一次。
# 2026-12-10 实测一次白天补跑 68 分钟，其中 30.7 分钟是这段死等 —— 而当天唯一的故障是
# 通达信 16 台主机全无响应（源端硬故障），睡 30 分钟不会让它复活，只让同步时长翻倍。
# 现在按**错误类型**分流：
#   硬故障（TDX/网络/DNS/TLS 指纹命中）→ 本轮直接放弃，不等待，交给下一次触发点；
#   锁冲突（另一个 daily 组还在跑）→ 短退避 60s，最多 2 次；
#   其余（限流、偶发超时等）→ 退避 $StaleDelaySec 秒，最多 $StaleRetryMaxTry 次。
$StaleDelaySec      = 120
$StaleRetryMaxTry   = 2
$LockConflictWaitSec = 60
$HardFailurePatterns = @(
    'no TDX server responded',
    'network down or all feeds degraded',
    'getaddrinfo failed',
    'Name or service not known',
    'Temporary failure in name resolution',
    'ConnectError',
    'ConnectionError',
    'Read timed out',
    'certificate verify failed',
    'SSLError',
    'CneUnavailable'
)
$LockConflictPattern = 'Another daily group is still running'

# ── 判断是否启用 GUI 模式 ─────────────────────────────────────────────
$UseGui = (-not $NoGui) -and [System.Environment]::UserInteractive -and (Test-Path $GuiModule)

# ── 核心工作函数（可被前台或后台线程调用）─────────────────────────────
function Execute-CnePipeline {
    param(
        [hashtable]$SyncContext = $null,
        [string]$StatusFile = "",
        [string]$TradeDate = "",
        [bool]$NoStaleRetry = $false,
        [bool]$NoBackup = $false,
        [bool]$Quiet = $false,
        [bool]$SkipClean = $false,
        [bool]$SkipEtfFund = $false
    )

    $StaleRetry = -not $NoStaleRetry
    $delaySec = if ($env:CNE_STALE_DELAY_SEC) { [int]$env:CNE_STALE_DELAY_SEC } else { $StaleDelaySec }

    # 结构化状态管理（供 GUI 跨进程/跨线程原子读取）
    $resultsList = [System.Collections.Generic.List[psobject]]::new()
    $statusObj = [ordered]@{
        phase_name     = "环境准备与状态清理"
        phase_index    = 1
        phase_total    = 8
        progress_pct   = 0.0
        current_step   = "正在初始化数据同步环境..."
        active_dataset = ""
        results        = $resultsList
        is_completed   = $false
        is_success     = $false
        message        = ""
        updated_at     = (Get-Date -Format "HH:mm:ss")
    }

    function Save-StatusState {
        if ($StatusFile) {
            try {
                $statusObj.updated_at = (Get-Date -Format "HH:mm:ss")
                $json = $statusObj | ConvertTo-Json -Depth 5 -Compress
                [System.IO.File]::WriteAllText($StatusFile, $json, [System.Text.Encoding]::UTF8)
            } catch {}
        }
    }

    function Write-PipelineLog([string]$Msg) {
        $ts = Get-Date -Format "HH:mm:ss"
        $line = "[$ts] $Msg"
        Write-Host $line
        try { [System.IO.File]::AppendAllText($LogFile, "$line`n", [System.Text.Encoding]::UTF8) } catch {}
    }

    function Notify-Step([string]$stepText) {
        if ([string]::IsNullOrWhiteSpace($stepText)) { return }
        $trimmed = $stepText.Trim()
        # 彻底过滤 JSON 符号与行首行尾单字符
        if ($trimmed -match '^[\s\{\}\[\]\,\"''\:]+$') { return }
        if ($trimmed -match '^\d+$') { return }

        $statusObj.current_step = $trimmed
        Save-StatusState
        if ($SyncContext) {
            $SyncContext.CurrentStep = $trimmed
        }
    }

    function Notify-ActiveDataset([string]$dataset) {
        if ([string]::IsNullOrWhiteSpace($dataset)) { return }
        $statusObj.active_dataset = $dataset
        Save-StatusState
    }

    function Notify-Phase([string]$phaseName, [int]$idx, [int]$total, [double]$pct) {
        $statusObj.phase_name   = $phaseName
        $statusObj.phase_index  = $idx
        $statusObj.phase_total  = $total
        $statusObj.progress_pct = [math]::Round($pct, 1)
        Save-StatusState
        if ($SyncContext) {
            $SyncContext.PhaseName  = $phaseName
            $SyncContext.PhaseIndex = $idx
            $SyncContext.PhaseTotal = $total
            $SyncContext.ProgressPct= $pct
            $SyncContext.PhaseChanged = $true
        }
    }

    function Record-Result([string]$dataset, [string]$status, [int]$rows, [string]$elapsed, [string]$note) {
        $item = [pscustomobject]@{
            Dataset = $dataset
            Status  = $status
            Rows    = $rows
            Elapsed = $elapsed
            Note    = $note
        }
        $resultsList.Add($item)
        Save-StatusState
        if ($SyncContext -and $SyncContext.NewResults) {
            $SyncContext.NewResults.Enqueue($item)
        }
    }

    # 回填某个波次的逐数据集对账行。成功与失败波次都要调用。
    # 2026-11-16 事故：回填只在失败分支里做，于是 core/fundamentals/capital/
    # macro_risk 这几个跑成功的波次一条记录都没有，看板 56 行里只有 18 行有状态，
    # 剩下 38 行永远停在初始文案"排队等待中"——看起来像还有一堆任务在排队。
    # $BlockedNote 为空表示波次成功：manifest 里没有批次的数据集是"本轮无排程"
    # （周期跳过/未启用），不能记成失败。
    function Publish-WaveRows([string]$Wave, [string]$BlockedNote) {
        if (-not $Global:CnePredefinedSteps) { return }

        $recordedNames = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
        foreach ($r in $resultsList) { [void]$recordedNames.Add($r.Dataset) }

        $batchByDataset = @{}
        if ($script:LastRunId) {
            $statusOutput = & $Cne @("status", "--run-id", $script:LastRunId, "--config", $Config) 2>&1 | Out-String
            try {
                $runStatus = $statusOutput | ConvertFrom-Json
                if ($runStatus -and $runStatus.batches) {
                    # 一个 dataset 一次 run 可能有多个批次（分片/ownership/
                    # 重试 supersede），单挑一条会按 batch_id 顺序覆盖而误判
                    # 整体。按 dataset 聚合：任一 failed 或未完成(running/
                    # stale)则 failed，有 warning 则 warning，全成功才 success。
                    foreach ($g in ($runStatus.batches | Where-Object { $_.dataset } | Group-Object dataset)) {
                        $agg = $null; $rows = 0; $allSkip = $true
                        foreach ($b in $g.Group) {
                            switch ($b.status) {
                                "success"    { if ($null -eq $agg) { $agg = "success" }; $allSkip = $false }
                                "warning"    { if ($agg -ne "failed") { $agg = "warning" }; $allSkip = $false }
                                "failed"     { $agg = "failed"; $allSkip = $false }
                                "running"    { $agg = "failed"; $allSkip = $false }
                                "stale"      { $agg = "failed"; $allSkip = $false }
                                "superseded" { if ($null -eq $agg) { $agg = "success" } }
                                "skip"       { }
                                "skipped"    { }
                                default      { $agg = "failed"; $allSkip = $false }
                            }
                            if ($b.status -eq "success") { $rows += $b.rows_written }
                        }
                        if ($null -eq $agg) { $agg = if ($allSkip) { "skip" } else { "failed" } }
                        $batchByDataset[$g.Name] = [pscustomobject]@{ status = $agg; rows_written = $rows }
                    }
                }
            } catch {
                Write-PipelineLog "wave $Wave manifest 回查失败: $($_.Exception.Message)"
                $batchByDataset = @{}
            }
        }

        foreach ($pre in $Global:CnePredefinedSteps) {
            if ($pre.Wave -ne $Wave -or $recordedNames.Contains($pre.Dataset)) { continue }
            if ($batchByDataset.ContainsKey($pre.Dataset)) {
                $b = $batchByDataset[$pre.Dataset]
                switch ($b.status) {
                    "success" { Record-Result $pre.Dataset "success" ([int]$b.rows_written) "--" "实际成功（manifest 确认）" }
                    "warning" { Record-Result $pre.Dataset "warning" ([int]$b.rows_written) "--" "带警告完成（manifest 确认）" }
                    { $_ -eq "skipped" -or $_ -eq "skip" } { Record-Result $pre.Dataset "skip" 0 "--" "同周期最新（manifest 确认）" }
                    "failed"  { Record-Result $pre.Dataset "failed" 0 "--" $BlockedNote }
                    default   { Record-Result $pre.Dataset "failed" 0 "--" "manifest 状态未完成: $($b.status)" }
                }
            } elseif ($BlockedNote) {
                # manifest 无该批次记录 + 波次失败 = 本轮确实未执行（锁冲突/进程中断等）
                Record-Result $pre.Dataset "failed" 0 "--" "未执行: 波次中断未产生 batch 记录"
            } else {
                Record-Result $pre.Dataset "skip" 0 "--" "本轮无排程（周期跳过/未启用）"
            }
        }
    }

    function Run-CneCommand([string[]]$CmdArgs) {
        if ($Quiet -and ($CmdArgs -contains "run" -and $CmdArgs -contains "daily")) {
            $CmdArgs = @($CmdArgs) + "--quiet"
        }
        $fullArgs = @($CmdArgs) + "--config", $Config

        $lines = [System.Collections.Generic.List[string]]::new()
        $script:LastCmdErrors = [System.Collections.Generic.List[string]]::new()
        $script:LastRunId = ""
        $script:LastAnchor = ""
        & $Cne @fullArgs 2>&1 | ForEach-Object {
            $line = $_.ToString()
            Write-Host $line
            $lines.Add($line)

            # `status --datasets` 首行给出上一个交易日，供漏跑兜底定位 catchup 目标
            if ($line -match 'last trading day:\s*(\d{4}-\d{2}-\d{2})') {
                $script:LastAnchor = $matches[1]
            }

            # 捕获 cne run daily 结尾的 {"run_id": ...} JSON，供失败波次回查 manifest 真实批次
            if ($line -match '"run_id"\s*:\s*"([^"]+)"') {
                $script:LastRunId = $matches[1]
            }

            # 解析实时 step 进度与有业务含义的状态
            if ($line -match "Step\s+(\w+)\s+success\s+in\s+([\d\.]+)s\s+\((\d+)\s+rows\)") {
                $ds = $matches[1]
                Record-Result $ds "success" ([int]$matches[3]) "$($matches[2])s" "更新成功"
                $cn = if ($Global:CneDatasetNames[$ds]) { $Global:CneDatasetNames[$ds] } else { $ds }
                Notify-Step "$cn ($ds) 增量同步完成 (+$($matches[3]) 行)"
            } elseif ($line -match "Step\s+(\w+)\s+warning\s+in\s+([\d\.]+)s\s+\((\d+)\s+rows\)") {
                $ds = $matches[1]
                Record-Result $ds "warning" ([int]$matches[3]) "$($matches[2])s" "有警告提示"
                $cn = if ($Global:CneDatasetNames[$ds]) { $Global:CneDatasetNames[$ds] } else { $ds }
                Notify-Step "$cn ($ds) 带有警告提示完成"
            } elseif ($line -match "Step\s+(\w+)\s+failed\s+after\s+([\d\.]+)s") {
                $ds = $matches[1]
                Record-Result $ds "failed" 0 "$($matches[2])s" "执行失败"
                $cn = if ($Global:CneDatasetNames[$ds]) { $Global:CneDatasetNames[$ds] } else { $ds }
                Notify-Step "⚠️ $cn ($ds) 同步失败"
            } elseif ($line -match "(\w+):\s+cadence\s+skip") {
                $ds = $matches[1]
                Record-Result $ds "skip" 0 "<1s" "同周期最新无需重扫"
                $cn = if ($Global:CneDatasetNames[$ds]) { $Global:CneDatasetNames[$ds] } else { $ds }
                Notify-Step "$cn ($ds) 本周期已最新，自动跳过"
            } elseif ($line -match "(\w+):\s+fell\s+back\s+to\s+(\w+)\s+\((\d+)\s+rows\)") {
                $ds = $matches[1]
                Record-Result $ds "success" ([int]$matches[3]) "--" "降级至 $($matches[2]) 成功"
                $cn = if ($Global:CneDatasetNames[$ds]) { $Global:CneDatasetNames[$ds] } else { $ds }
                Notify-Step "$cn ($ds) 东财断连，降级至 $($matches[2]) 完成"
            } elseif ($line -match "(\w+):\s+fetching\s+(.*)") {
                $ds = $matches[1]
                $cn = if ($Global:CneDatasetNames[$ds]) { $Global:CneDatasetNames[$ds] } else { $ds }
                Notify-ActiveDataset $ds
                Notify-Step "正在从数据源拉取: $cn ($ds)..."
            } elseif ($line -match "(\w+):\s+(\d+)\s+new\s+rows\s+merged") {
                $ds = $matches[1]
                $cn = if ($Global:CneDatasetNames[$ds]) { $Global:CneDatasetNames[$ds] } else { $ds }
                Notify-Step "正在合并写入数据湖: $cn ($ds) (+$($matches[2]) 行)"
            } elseif ($line -match "THS sweep:\s+(\d+/\d+)\s+boards") {
                Notify-ActiveDataset "sector_bars"
                Notify-Step "正在扫描同花顺板块行情: $($matches[1])..."
            } elseif ($line -match "st_coverage:\s+skipping\s+receipt") {
                # 忽略内部未就绪凭证跳过日志
            } elseif ($line -match '^(Error|Traceback)\b' -or $line -match '\b(ERROR|CRITICAL)\b') {
                # 捕获失败原因（摄入锁被占用、Traceback 等），供完成摘要与受阻标记点名
                $script:LastCmdErrors.Add($line)
            }
        }
        if ($lines.Count -gt 0) {
            $text = ($lines -join "`n") + "`n"
            try { [System.IO.File]::AppendAllText($LogFile, $text, [System.Text.Encoding]::UTF8) } catch {}
        }
        return $LASTEXITCODE
    }

    function Run-PyCommand([string[]]$CmdArgs, [string]$JobName) {
        $script:LastCmdErrors = [System.Collections.Generic.List[string]]::new()
        Write-PipelineLog "$JobName start"
        Notify-Step "正在执行: $JobName"
        $lines = [System.Collections.Generic.List[string]]::new()
        & $Py @CmdArgs 2>&1 | ForEach-Object {
            $line = $_.ToString()
            Write-Host $line
            $lines.Add($line)
            Notify-Step $line
            if ($line -match '^(Error|Traceback)\b' -or $line -match '\b(ERROR|CRITICAL)\b') {
                $script:LastCmdErrors.Add($line)
            }
        }
        if ($lines.Count -gt 0) {
            $text = ($lines -join "`n") + "`n"
            try { [System.IO.File]::AppendAllText($LogFile, $text, [System.Text.Encoding]::UTF8) } catch {}
        }
        $exitCode = $LASTEXITCODE
        if ($exitCode -eq 0) {
            Write-PipelineLog "$JobName OK"
            Record-Result $JobName "success" 0 "--" "更新成功"
        } else {
            Write-PipelineLog "$JobName FAILED (exit=$exitCode)"
            foreach ($e in $script:LastCmdErrors) { $failErrors.Add($e) }
            $errFirst = ""
            if ($script:LastCmdErrors.Count -gt 0) { $errFirst = ($script:LastCmdErrors[0] -replace '\s+', ' ').Trim() }
            $note = if ($errFirst) { "失败: $errFirst" } else { "执行失败" }
            Record-Result $JobName "failed" 0 "--" $note
        }
        return $exitCode
    }

    # ── 开始执行流程 ──────────────────────────────────────────────────
    $dateArg = @()
    if ($TradeDate) { $dateArg = @("--trade-date", $TradeDate) }
    $dispDate = if ($TradeDate) { $TradeDate } else { "今日 (Today)" }

    Write-PipelineLog "==== CNE daily pipeline start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') trade_date=$dispDate ===="

    # 阶段 0: 环境准备与清理
    Notify-Phase "环境准备与状态清理" 1 8 5.0
    Write-PipelineLog "--- reconcile stale runs ---"
    $null = Run-CneCommand @("clean", "--reconcile-runs", "--dry-run")

    # 失败原因收集（跨波次/跨命令累积，供完成摘要点名）
    $failErrors = [System.Collections.Generic.List[string]]::new()
    $failedGates  = @()
    $failedSoft   = @()
    $summary      = [System.Collections.Generic.List[pscustomobject]]::new()

    # 阶段 1..6: 依次执行 WaveList
    $waveNamesCn = @{
        "core"         = "Core (核心行情与基础参考)"
        "fundamentals" = "Fundamentals (财务基本面与披露)"
        "capital"      = "Capital (资金流与估值)"
        "macro_risk"   = "Macro & Risk (宏观与风险)"
        "signals"      = "Signals (事件披露与信号)"
        "research"     = "Research (舆情分析与研究)"
    }

    $waveIdx = 0
    foreach ($wave in $WaveList) {
        $waveIdx++
        $cnTitle = if ($waveNamesCn[$wave]) { $waveNamesCn[$wave] } else { $wave }
        $pct = 10.0 + ($waveIdx / $WaveList.Count) * 60.0
        Notify-Phase $cnTitle ($waveIdx + 1) 8 $pct
        Write-PipelineLog "--- wave: $wave ($cnTitle) ---"

        $exitCode = Run-CneCommand (@("run", "daily", "--group", $wave) + $dateArg)

        $isGate = $GateWaves -contains $wave
        if ($exitCode -eq 0) {
            Write-PipelineLog "wave $wave OK"
            $summary.Add([pscustomobject]@{ Wave = $wave; Status = "OK"; Kind = $(if ($isGate) { "gate" } else { "soft" }) })
            # 成功波次同样要回填对账行，否则看板里这些数据集一直停在初始文案
            # "排队等待中"，看起来像还有几十个任务在排队（2026-11-16 实测 56 行
            # 只有 18 行有状态，全部来自失败波次 + 收尾两项）。
            Publish-WaveRows $wave ""
        } else {
            Write-PipelineLog "wave $wave FAILED (exit=$exitCode, see $LogFile)"
            $summary.Add([pscustomobject]@{ Wave = $wave; Status = "FAILED"; Kind = $(if ($isGate) { "gate" } else { "soft" }) })
            foreach ($e in $script:LastCmdErrors) { $failErrors.Add($e) }
            $errFirst = ""
            if ($script:LastCmdErrors.Count -gt 0) { $errFirst = ($script:LastCmdErrors[0] -replace '\s+', ' ').Trim() }
            $blockedNote = if ($errFirst) { "受阻: $errFirst" } else { "受阻未执行: 前置步骤报错导致波次提前中断" }
            if ($isGate) {
                $failedGates += $wave
            } else {
                $failedSoft += $wave
            }
            # 波次失败：回查该 run 的 manifest 真实逐数据集批次，缺失项按真实状态补齐，
            # 避免 --quiet 吞掉 INFO 成功行导致"实际成功被误标 failed"的级联误报。
            Publish-WaveRows $wave $blockedNote

            # 对账后回看：该 wave 若没有任何真实 failed（只有 success/warning/
            # skip），就不是失败，只是"带警告完成"。把它从 soft 失败里撤掉，
            # 避免看板把 fund_fees / namechange / sector_bars 这类预期 warning
            # 报成"存在失败项"（2026-10-19 实测：roll 后仍被标 soft FAILED）。
            if (-not $isGate -and $Global:CnePredefinedSteps) {
                $waveDatasets = @($Global:CnePredefinedSteps | Where-Object { $_.Wave -eq $wave } | ForEach-Object { $_.Dataset })
                $waveFailed = @($resultsList | Where-Object { $waveDatasets -contains $_.Dataset -and $_.Status -eq 'failed' })
                if ($waveFailed.Count -eq 0) {
                    $failedSoft = @($failedSoft | Where-Object { $_ -ne $wave })
                    Write-PipelineLog "wave $wave 无真实失败项（仅 warning），不计入 soft 失败"
                }
            }
        }
    }

    # 命中任一指纹即返回 $true（按字面匹配，不用正则语义）。
    function Test-ErrorPattern([object]$Errors, [string[]]$Patterns) {
        foreach ($e in @($Errors)) {
            if ($null -eq $e) { continue }
            $t = [string]$e
            foreach ($p in $Patterns) {
                if ($t.IndexOf($p, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) { return $true }
            }
        }
        return $false
    }

    # data/etf/etf_panel.parquet 最新一行的日期距今多少个日历日；读不到返回 $null。
    # 用它把"面板停止更新"变成可判定的条件，而不是靠人偶尔看一眼。
    function Get-EtfPanelLagDays() {
        $panel = Join-Path $RepoRoot "data\etf\etf_panel.parquet"
        if (-not (Test-Path $panel)) { return $null }
        $pyCode = @"
import datetime as dt
import pandas as pd
col = pd.to_datetime(pd.read_parquet(r'$panel', columns=['date'])['date'])
print((dt.date.today() - col.max().date()).days)
"@
        try {
            $out = & $Py -c $pyCode 2>$null
            if ($null -ne $out -and "$out".Trim() -match '^-?\d+$') { return [int]"$($out)".Trim() }
        } catch {}
        return $null
    }

    # 阶段 7: ETF/基金/指数面板刷新
    #
    # 2026-12-03 事故：data/etf/etf_panel.parquet 自 2026-10-26 起 38 天没更新
    # （26 个交易日），而这条链路本身每晚都在跑 —— 阶段 7 从 10-26 之后在每份
    # 日志里都不再出现，是**静默跳过**：既不写日志，也不写对账行，看板那格
    # "ETF/基金面板刷新" 永远停在"排队等待中"，没有任何地方会报出来。
    # 于是修两条：
    #   ① 无论如何都写一行对账结果（跳过也要写，带原因），让沉默不再可能；
    #   ② -SkipEtfFund 只作为"省一次抓取"的优化，不是让数据烂掉：面板滞后超过
    #      $EtfPanelMaxLagDays 天时强制刷新，并写进日志。
    $etfStatus = "skipped"
    Notify-Phase "ETF/基金/指数面板刷新" 7 8 75.0
    $EtfPanelMaxLagDays = 5   # 日历日；5 天 ≈ 3 个交易日，跨周末不会误触发
    $etfLagDays = Get-EtfPanelLagDays
    $etfForced = $false
    if ($SkipEtfFund -and ($null -ne $etfLagDays) -and ($etfLagDays -gt $EtfPanelMaxLagDays)) {
        $etfForced = $true
        Write-PipelineLog "ETF 面板已滞后 $etfLagDays 天（阈值 $EtfPanelMaxLagDays），忽略 -SkipEtfFund 强制刷新"
    }
    if ((-not $SkipEtfFund) -or $etfForced) {
        Write-PipelineLog "--- ETF/基金/指数刷新 ---"
        $cmdArgs = @($RefreshData, "--skip-stock-panel", "--no-sync-pg", "--no-rebuild-panel")
        $etfExit = Run-PyCommand $cmdArgs "etf_fund_refresh"
        if ($etfExit -eq 0) {
            $etfStatus = "OK"
            $etfNewLag = Get-EtfPanelLagDays
            if ($null -ne $etfNewLag -and $etfNewLag -gt $EtfPanelMaxLagDays) {
                Write-PipelineLog "ETF 面板刷新后仍滞后 $etfNewLag 天（源端可能未更新）"
                Record-Result "etf_fund_refresh" "warning" 0 "--" "刷新后仍滞后 $etfNewLag 天"
            }
        } else {
            $etfStatus = "FAILED"
            $failedSoft += "etf-fund"
        }
    } else {
        $lagText = if ($null -eq $etfLagDays) { "读不到面板日期" } else { "面板滞后 $etfLagDays 天" }
        Write-PipelineLog "--- ETF/基金/指数刷新 跳过（-SkipEtfFund；$lagText）---"
        Record-Result "etf_fund_refresh" "skip" 0 "--" "已跳过（-SkipEtfFund；$lagText）"
    }

    # 阶段 8: 漏跑兜底 + stale 补抓
    Notify-Phase "滞后补抓与健康检查" 8 8 90.0
    $staleStatus = "skipped"
    # 2026-10-19：原先 gate 失败就整段跳过补抓（`-and $failedGates.Count -eq 0`），
    # 结果是"当晚失败 → 当晚没有任何自动重跑 → 只能次日人工补"，这正是用户
    # 长期抱怨"每次都要手动补"的直接原因。gate 失败时同样要补：失败的 step
    # 水位未推进，在 stale 判定里就是 stale，--stale-only 会把它捡回来。
    if ($StaleRetry) {
        Write-PipelineLog "--- stale probe ---"
        $script:LastAnchor = ""
        $staleExit = Run-CneCommand @("status", "--datasets")
        $anchor = $script:LastAnchor
        $today  = Get-Date -Format "yyyy-MM-dd"
        # 2026-10-25 补：漏跑兜底。任务未触发（关机/休眠）时下一个触发点可能是周末，
        # 非交易日直接 skip；而 --stale-only 用"今天"做 trade_date 同样会被判非交易日
        # 跳过，于是整个交易日静默丢失（2026-10-23 就是这样丢的）。此时先把 core 波
        # catchup 到 anchor，再补滞后项。
        if ($staleExit -ne 0 -and $anchor -and $anchor -lt $today) {
            Write-PipelineLog "missed session $anchor (today $today) — catchup core before stale retry"
            Notify-Step "检测到 $anchor 整晚未跑，先补齐该交易日..."
            $catchExit = Run-CneCommand @("run", "catchup", "--trade-date", $anchor)
            Write-PipelineLog "catchup exit=$catchExit"
            $staleExit = Run-CneCommand @("status", "--datasets")
        }
        if ($staleExit -eq 0) {
            Write-PipelineLog "nothing stale — no retry needed"
            $staleStatus = "not needed"
            Record-Result "stale_retry" "skip" 0 "--" "全量对齐，无需补抓"
        } else {
            # 先诊断这次"stale"的性质，再决定要不要等、等多久。
            # 硬故障类（TDX 全挂、DNS 掉、TLS 断）等待无意义：直接记 skip 并写明原因，
            # 把补抓交给 23:00 的 QuantUIDataStaleRetry 或次日轮次。
            $probeErrors = @($script:LastCmdErrors) + @($failErrors)
            $errFirst = ""
            if (@($probeErrors).Count -gt 0) { $errFirst = (([string]@($probeErrors)[0]) -replace '\s+', ' ').Trim() }
            $err60 = if ($errFirst.Length -gt 120) { $errFirst.Substring(0, 120) } else { $errFirst }

            if (Test-ErrorPattern $probeErrors $HardFailurePatterns) {
                Write-PipelineLog "stale retry 跳过：源端硬故障（$err60）—— 等待不会恢复，交给下一次触发点"
                $staleStatus = "skipped-hard-failure"
                Record-Result "stale_retry" "skip" 0 "--" "源端硬故障，本轮不重试（$err60）"
            } else {
                $staleDateArg = $dateArg
                if (-not $TradeDate -and $anchor -and $anchor -lt $today) {
                    $staleDateArg = @("--trade-date", $anchor)
                }
                $attempt = 0
                $retryExit = 1
                while ($attempt -lt $StaleRetryMaxTry -and $retryExit -ne 0) {
                    $attempt++
                    # 锁冲突只等 60s（另一个 daily 组快跑完了，没必要等 2 分钟以上）
                    $waitSec = if ($attempt -eq 1 -and (Test-ErrorPattern $probeErrors @($LockConflictPattern))) {
                        $LockConflictWaitSec
                    } else {
                        $delaySec
                    }
                    if ($waitSec -gt 0) {
                        Write-PipelineLog "第 $attempt/$StaleRetryMaxTry 次补抓前退避 ${waitSec}s（原因：$(if ($waitSec -eq $LockConflictWaitSec) { '锁冲突' } else { '疑似瞬时抖动' })）"
                        Notify-Step "等待 ${waitSec}s 后重试补抓（第 $attempt 次）..."
                        $rem = $waitSec
                        while ($rem -gt 0) {
                            $sleepStep = [math]::Min(5, $rem)
                            Start-Sleep -Seconds $sleepStep
                            $rem -= $sleepStep
                        }
                    }
                    $retryExit = Run-CneCommand (@("run", "daily", "--stale-only") + $staleDateArg)
                    $probeErrors = @($script:LastCmdErrors)
                }
                if ($retryExit -eq 0) {
                    Write-PipelineLog "stale retry OK（第 $attempt 次）"
                    $staleStatus = "OK"
                    Record-Result "stale_retry" "success" 0 "--" "补抓完成（第 $attempt 次）"
                } elseif (Test-ErrorPattern $probeErrors @($LockConflictPattern)) {
                    Write-PipelineLog "stale retry 放弃：ingestion 锁被另一 daily 组占用（已试 $attempt 次）"
                    $staleStatus = "skipped-locked"
                    Record-Result "stale_retry" "skip" 0 "--" "ingestion 锁被占用，已试 $attempt 次"
                } else {
                    $note = ""
                    if (@($probeErrors).Count -gt 0) { $note = (([string]@($probeErrors)[0]) -replace '\s+', ' ').Trim() }
                    if ($note.Length -gt 120) { $note = $note.Substring(0, 120) }
                    Write-PipelineLog "stale retry FAILED（已试 $attempt 次，see $LogFile）"
                    $staleStatus = "FAILED"
                    $failedSoft += "stale-retry"
                    foreach ($e in $probeErrors) { $failErrors.Add($e) }
                    Record-Result "stale_retry" "failed" 0 "--" $(if ($note) { "补抓失败: $note" } else { "部分补抓失败" })
                }
            }
        }
    } else {
        # 被 -NoStaleRetry 关掉时同样要留一行：否则看板那格永远停在"排队等待中"，
        # 与阶段 7 静默跳过是同一类问题。
        Write-PipelineLog "--- stale probe 跳过（-NoStaleRetry）---"
        Record-Result "stale_retry" "skip" 0 "--" "已禁用（-NoStaleRetry）"
    }

    # 阶段 8.2: curated 镜像对账。compact 被打断的那天，external 归档照样有数据，
    # 只是 curated 少一个分区；而水位读的是 external，会正常越过缺口 —— stale 探测
    # 和 --stale-only 都只按水位判，看不见它（2026-11-06 事故就是这样漏的，只能人工
    # backfill）。这里按交易日历逐日对账，把缺的交易日从 external 镜像回 curated。
    $mirrorStatus = "skipped"
    Write-PipelineLog "--- curated mirror reconcile ---"
    $healExit = Run-CneCommand @("heal", "--lookback", "30")
    if ($healExit -eq 0) {
        $mirrorStatus = "OK"
        Record-Result "curated_mirror" "success" 0 "--" "镜像对账完成"
    } else {
        Write-PipelineLog "curated mirror reconcile FAILED (see $LogFile)"
        $mirrorStatus = "FAILED"
        $failedSoft += "curated-mirror"
        Record-Result "curated_mirror" "failed" 0 "--" "镜像对账失败"
    }

    # 阶段 8.5: 全湖体检与统计。此前 health-latest 停在 2026-09-27、stats 停在
    # 2026-10-12 —— 两步都不在每日链路里，所以 3 天停摆没有任何自动检查发现。
    if (-not $SkipHealth) {
        Write-PipelineLog "--- health snapshot & stats ---"
        Notify-Step "正在生成全湖体检快照..."
        $hExit = Run-CneCommand @("audit", "--full")
        if ($hExit -eq 0) {
            Record-Result "lake_health" "success" 0 "--" "全湖体检通过"
        } else {
            Write-PipelineLog "audit --full exit=$hExit — findings in meta/quality/health-latest.json"
            Record-Result "lake_health" "warning" 0 "--" "体检有发现项"
        }
        $sExit = Run-CneCommand @("stats", "refresh")
        if ($sExit -ne 0) { Write-PipelineLog "stats refresh exit=$sExit" }
        # 源健康探测：每源一次请求，结果落 meta/source_health。有了这条历史，
        # 才能把"源挂了"和"我们没跑"区分开（10-19/21 两晚就是靠它才看清）。
        $srcExit = Run-CneCommand @("sources")
        if ($srcExit -ne 0) { Write-PipelineLog "sources probe exit=$srcExit" }
    }

    # Meta 备份与清理
    Write-PipelineLog "--- backup & clean ---"
    Notify-Step "正在执行元数据备份与清理..."
    if (-not $NoBackup) {
        try {
            $metaDir = Join-Path $CneRoot "data\quant_dataset\_cnequity\meta"
            if (Test-Path $metaDir) {
                $ts = Get-Date -Format "yyyyMMdd-HHmmss"
                $archive = Join-Path $BackupDir "meta-$ts.zip"
                $tempDir  = Join-Path $env:TEMP "cne_backup_$ts"
                $null = New-Item -ItemType Directory -Force -Path $tempDir
                foreach ($sub in @("state", "quality")) {
                    $src = Join-Path $metaDir $sub
                    if (Test-Path $src) { Copy-Item $src $tempDir -Recurse }
                }
                Compress-Archive -Path (Join-Path $tempDir "*") -DestinationPath $archive -Force
                Remove-Item $tempDir -Recurse -Force
                Record-Result "meta_backup" "success" 0 "--" "备份完成: $(Split-Path $archive -Leaf)"
            }
        } catch {}
    }

    if (-not $SkipClean) {
        $null = Run-CneCommand @("clean")
    }

    # ── 汇总评估 ──────────────────────────────────────────────────────────
    Notify-Phase "流水线更新完成" 8 8 100.0
    $doneMessage = ""

    # 失败原因摘要：取第一条错误行压成单行并截断，让完成摘要直接点名原因
    $reasonText = ""
    if ($failErrors.Count -gt 0) {
        $r = (($failErrors | Select-Object -First 1) -replace '\s+', ' ').Trim()
        if ($r.Length -gt 90) { $r = $r.Substring(0, 90) + "…" }
        $reasonText = " — $r"
    }

    if ($failedGates.Count -gt 0) {
        $isAllSuccess = $false
        $doneMessage = "核心门禁失败: $($failedGates -join ', ')$reasonText"
        Write-PipelineLog "==== daily pipeline DONE — GATE FAILED: $($failedGates -join ', ')$reasonText ===="
    } elseif ($failedSoft.Count -gt 0) {
        $isAllSuccess = $SoftFailOk
        # 点名失败项：优先逐个数据集（中文名对照），超过 8 个收敛为计数
        $failedNames = @(
            $resultsList | Where-Object { $_.Status -eq 'failed' } | ForEach-Object {
                $cn = if ($Global:CneDatasetNames[$_.Dataset]) { $Global:CneDatasetNames[$_.Dataset] } else { $_.Dataset }
                "$cn($($_.Dataset))"
            } | Select-Object -Unique
        )
        $names = if ($failedNames.Count -gt 0) {
            $head = ($failedNames | Select-Object -First 8) -join '、'
            if ($failedNames.Count -gt 8) { "$head 等 $($failedNames.Count) 项" } else { $head }
        } else {
            $failedSoft -join ', '
        }
        $doneMessage = "数据同步完成，失败项: $names$reasonText"
        Write-PipelineLog "==== daily pipeline DONE — soft FAILED (warn-only): $($failedSoft -join ', ')$reasonText ===="
    } else {
        # 波次全成功只代表"摄入完成"，不等于"数据可用"：2026-11-16 实测 signals /
        # research 两个波次 exit=1、audit 报 1 error + BLOCKED，最终仍写"全部数据集
        # 与波次同步成功"。体检结论必须进摘要，error 还必须翻转 is_success。
        $healthFile = Join-Path $CneRoot "data\quant_dataset\_cnequity\meta\quality\health-latest.json"
        $healthErr = 0; $healthWarn = 0
        if (Test-Path $healthFile) {
            try {
                $hj = [System.IO.File]::ReadAllText($healthFile, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
                $healthErr  = [int]$hj.findings_by_severity.error
                $healthWarn = [int]$hj.findings_by_severity.warning
            } catch {}
        }
        if ($healthErr -gt 0) {
            $isAllSuccess = $false
            $doneMessage = "数据已入库，但体检有 $healthErr 项 error / $healthWarn 项 warning（详见 health-latest.json）"
            Write-PipelineLog "==== daily pipeline DONE — health ERROR: $healthErr error / $healthWarn warning ===="
        } elseif ($healthWarn -gt 0) {
            $isAllSuccess = $true
            $doneMessage = "数据已全部入库；体检有 $healthWarn 项 warning（无 error）"
            Write-PipelineLog "==== daily pipeline DONE ok — $healthWarn health warning(s) ===="
        } else {
            $isAllSuccess = $true
            $doneMessage = "全部数据集与波次同步成功！"
            Write-PipelineLog "==== daily pipeline DONE ok ===="
        }
    }

    $statusObj.is_completed = $true
    $statusObj.is_success   = $isAllSuccess
    $statusObj.message      = $doneMessage
    Save-StatusState

    if ($SyncContext) {
        $SyncContext.IsSuccess   = $isAllSuccess
        $SyncContext.Message     = $doneMessage
        $SyncContext.IsCompleted = $true
    }

    return $(if ($failedGates.Count -gt 0) { 1 } else { 0 })
}

# ── 执行分支：GUI 桌面浮窗模式 vs CLI 纯命令行模式 ───────────────────────
if ($UseGui) {
    # 隐藏控制台黑框窗口
    try {
        $consolePtr = [Cne.WinUtil]::GetConsoleWindow()
        if ($consolePtr -and $consolePtr -ne [IntPtr]::Zero) {
            [void][Cne.WinUtil]::ShowWindow($consolePtr, 0) # 0 = SW_HIDE
        }
    } catch {}

    # 加载 WPF GUI 模块
    Add-Type -AssemblyName PresentationFramework, PresentationCore, WindowsBase
    Import-Module $GuiModule -Force

    $effectiveDate = if ($TradeDate) { $TradeDate } else { (Get-Date -Format "yyyy-MM-dd") }
    $app = New-CneDailyGuiApp -TradeDate $effectiveDate -LogPath $LogFile

    # 状态文件路径（CLI 子进程与前台 GUI 通信媒介）
    $activeStatusFile = if ($StatusFile) { $StatusFile } else { Join-Path $LogDir "daily-sync-status.json" }
    try { Remove-Item $activeStatusFile -Force -ErrorAction SilentlyContinue } catch {}

    # 启动后台 CLI 独立工作进程（彻底解决 ThreadJob 跨 Runspace 丢失函数与变量的问题）
    $pwshBin = (Get-Command pwsh.exe -ErrorAction SilentlyContinue).Source
    if (-not $pwshBin) { $pwshBin = "pwsh.exe" }

    # 子进程命令行在**父进程**里拼好，整体作为一个字符串数组传进去。
    #
    # 2026-12-08 事故（面板停更 43 天）：原来把开关按 `[bool]$NoStaleRetry` 这种
    # 表达式传给 `Start-ThreadJob -ArgumentList`，本机 ThreadJob 会把参数当**命令
    # 文本**再解析一遍，于是子进程收到的不是布尔 False，而是字面字符串
    # `"[bool]False"`（实测 `GetType()` = String、取值就是这段源码文本）。
    # 非空字符串在 `if ($x)` 里恒为真 ⇒ `-NoGui` 子进程**每晚都带着全部 5 个开关**
    # 在跑：`-NoStaleRetry`（stale 补抓整段跳过）、`-SkipEtfFund`（ETF/基金面板刷新
    # 跳过，data/etf/etf_panel.parquet 因此停在 2026-10-26）、`-Quiet`（日志只剩
    # 警告，逐步骤进度全无）、`-SkipClean`、`-NoBackup`。
    # 两个静默后果叠在一起才让它长期没人发现：阶段被跳过 + 跳过时不写对账行。
    $childArgs = @(
        "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", $PSCommandPath, "-NoGui", "-StatusFile", $activeStatusFile
    )
    if ($TradeDate)     { $childArgs += @("-TradeDate", $TradeDate) }
    if ($NoStaleRetry)  { $childArgs += "-NoStaleRetry" }
    if ($NoBackup)      { $childArgs += "-NoBackup" }
    if ($Quiet)         { $childArgs += "-Quiet" }
    if ($SkipClean)     { $childArgs += "-SkipClean" }
    if ($SkipEtfFund)   { $childArgs += "-SkipEtfFund" }
    if ($SkipHealth)    { $childArgs += "-SkipHealth" }

    $workerJob = Start-ThreadJob -ScriptBlock {
        param($bin, $argv)
        & $bin @argv
        return $LASTEXITCODE
    } -ArgumentList $pwshBin, $childArgs

    # 前台 Dispatcher 轮询定时器
    $summaryShown = $false
    $recordedKeys = [System.Collections.Generic.HashSet[string]]::new()
    $lastPhase = ""
    $lastStep  = ""
    $script:autoCloseDeadline = $null

    # 自动关闭兜底：无人值守时没人点"确定关闭"，ShowDialog 会永远阻塞，计划任务
    # 一直停在 Running，把次日 21:30 的触发挡在"任务已在运行"外面（2026-11-16
    # 实测卡了 72 分钟）。只在汇总卡片出现后才开始计时，不影响正常查看。
    # 注意：tick 里要给脚本级变量赋值必须带 $script: 前缀，否则只改到回调局部。
    $autoCloseTimer = [System.Windows.Threading.DispatcherTimer]::new()
    $autoCloseTimer.Interval = [TimeSpan]::FromMinutes(1)
    $autoCloseTimer.add_Tick({
        if ($null -eq $script:autoCloseDeadline) { return }
        if ((Get-Date) -lt $script:autoCloseDeadline) { return }
        $autoCloseTimer.Stop()
        try {
            $app.txtFooterHint.Text = "无人值守超时，自动关闭卡片"
            $app.Window.Close()
        } catch {}
    })

    $pollTimer = [System.Windows.Threading.DispatcherTimer]::new()
    $pollTimer.Interval = [TimeSpan]::FromMilliseconds(100)

    $pollTimer.add_Tick({
        # 1. 尝试读取状态文件
        if (Test-Path $activeStatusFile) {
            try {
                $rawJson = [System.IO.File]::ReadAllText($activeStatusFile, [System.Text.Encoding]::UTF8)
                if ($rawJson) {
                    $st = $rawJson | ConvertFrom-Json
                    if ($st) {
                        if ($st.phase_name -and $st.phase_name -ne $lastPhase) {
                            $app.UpdatePhase($st.phase_name, [int]$st.phase_index, [int]$st.phase_total, [double]$st.progress_pct)
                            $lastPhase = $st.phase_name
                        }
                        if ($st.active_dataset) {
                            $app.SetStepRunning($st.active_dataset)
                        }
                        if ($st.current_step -and $st.current_step -ne $lastStep) {
                            $app.UpdateStep($st.current_step)
                            $lastStep = $st.current_step
                        }
                        if ($st.results) {
                            foreach ($r in $st.results) {
                                $rKey = "$($r.Dataset)_$($r.Status)_$($r.Rows)_$($r.Elapsed)"
                                if ($recordedKeys.Add($rKey)) {
                                    $app.RecordStepResult($r.Dataset, $r.Status, [int]$r.Rows, $r.Elapsed, $r.Note)
                                }
                            }
                        }
                        if ($st.is_completed -and -not $summaryShown) {
                            $summaryShown = $true
                            $app.ShowCompletionSummary([bool]$st.is_success, [string]$st.message)
                            $pollTimer.Stop()
                            if ($AutoCloseMinutes -gt 0) {
                                $script:autoCloseDeadline = (Get-Date).AddMinutes($AutoCloseMinutes)
                                $autoCloseTimer.Start()
                            }
                            return
                        }
                    }
                }
            } catch {}
        }

        # 2. 检查子工作进程状态（防呆异常捕获，绝不挂死在启动中）
        if ($workerJob.State -ne 'Running' -and -not $summaryShown) {
            $summaryShown = $true
            $jobExit = $null
            try { $jobExit = Receive-Job $workerJob } catch {}
            $isOk = ($jobExit -eq 0)
            $msg = if ($isOk) { "全部数据集与波次同步成功！" } else { "流水线执行异常终止 (退出码: $jobExit)，请查阅详细日志。" }
            $app.ShowCompletionSummary($isOk, $msg)
            $pollTimer.Stop()
            if ($AutoCloseMinutes -gt 0) {
                $script:autoCloseDeadline = (Get-Date).AddMinutes($AutoCloseMinutes)
                $autoCloseTimer.Start()
            }
        }
    })

    $pollTimer.Start()

    # 阻塞前台主线程展示 WPF 浮窗，直到用户点击“确定关闭”
    [void]$app.Window.ShowDialog()

    # 清理后台作业
    try {
        Wait-Job $workerJob -Timeout 2 | Out-Null
        Receive-Job $workerJob | Out-Null
        Remove-Job $workerJob -Force
    } catch {}

    exit 0
} else {
    # 纯命令行控制台模式（CLI）
    $activeStatusFile = if ($StatusFile) { $StatusFile } else { Join-Path $LogDir "daily-sync-status.json" }
    $exit = Execute-CnePipeline -StatusFile $activeStatusFile -TradeDate $TradeDate -NoStaleRetry ([bool]$NoStaleRetry) -NoBackup ([bool]$NoBackup) -Quiet ([bool]$Quiet) -SkipClean ([bool]$SkipClean) -SkipEtfFund ([bool]$SkipEtfFund)
    exit $exit
}
