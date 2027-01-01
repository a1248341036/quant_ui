param(
    [string]$Deadline = "08:00",
    [int]$ItemsPerRound = 6,
    [int]$MaxBatches = 20,
    [int]$MaxRounds = 0,
    [string]$EvalEnd = "2024-12-31",
    [string]$PythonExe = "",
    [switch]$RejectStyleDominated,
    [string]$RunDir = "",
    [int]$AuditEvery = 30,
    [switch]$SelfHeal,
    [string]$EvolveBranch = "rsi/auto-evolve",
    [int]$MaxSelfHealPatches = 2,
    [int]$MaxSelfHealRetries = 2,
    [int]$MaxCachedCols = 40,
    [switch]$NonPvOnly,
    [string]$Arms = "",
    [double]$AstMaxOverlap = 0.78
)

# PowerShell 7 overnight runner for RSI factor discovery.
# Owns `dsh headless` and the warm stdio resident_probe.py child process so
# `dsh` never inherits Python's Windows write restriction on ~/.dsh/profile files.
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$RepoRoot = Split-Path -Parent $PSScriptRoot
$WorkRoot = $RepoRoot
if ($SelfHeal) {
    $safeDirName = ($EvolveBranch -replace '[^A-Za-z0-9._-]', '-')
    $WorkRoot = Join-Path $RepoRoot ".worktrees\$safeDirName"
    if (-not (Test-Path $WorkRoot)) {
        Push-Location $RepoRoot
        try {
            $branchExists = git show-ref --verify --quiet "refs/heads/$EvolveBranch"
            if ($LASTEXITCODE -eq 0) {
                git worktree add $WorkRoot $EvolveBranch | Out-Null
            } else {
                git worktree add -b $EvolveBranch $WorkRoot HEAD | Out-Null
            }
            if ($LASTEXITCODE -ne 0) { throw "failed to create self-heal worktree $WorkRoot ($EvolveBranch)" }
        } finally {
            Pop-Location
        }
    }
}
if (-not [string]::IsNullOrWhiteSpace($RunDir)) {
    $Dir = $RunDir
} else {
    $Dir = Join-Path $RepoRoot "artifacts\_tmp\rsi_overnight_run"
}
$StateDir = Join-Path $Dir "state"
$Report = Join-Path $Dir "MORNING_METRICS_REPORT.md"
$LogFile = Join-Path $Dir "overnight.log"
$RoundsLog = Join-Path $StateDir "rounds_log.jsonl"
$Worker = Join-Path $WorkRoot "alphaagent\factor\mining\rsi\resident_probe.py"
$Helper = Join-Path $WorkRoot "scripts\rsi_overnight_step.py"

if ([string]::IsNullOrWhiteSpace($PythonExe)) {
    $PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
}
if (-not (Test-Path $PythonExe)) {
    throw "Python interpreter not found: $PythonExe"
}
$Py = $PythonExe
$env:PYTHONPATH = $WorkRoot
$env:QUANT_ARTIFACTS_ROOT = $RepoRoot
$env:PYTHONIOENCODING = "utf-8"

New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
$Utf8NoBom = [System.Text.UTF8Encoding]::new($false)

function Write-Log([string]$Message) {
    $line = "[$((Get-Date).ToString('yyyy-MM-dd HH:mm:ss'))] $Message"
    [System.IO.File]::AppendAllText($LogFile, $line + "`n", $Utf8NoBom)
    Write-Output $Message
}

$now = Get-Date
$hhmm = $Deadline.Split(':')
$deadlineDt = Get-Date -Hour ([int]$hhmm[0]) -Minute ([int]$hhmm[1]) -Second 0
if ($deadlineDt -le $now) { $deadlineDt = $deadlineDt.AddDays(1) }
$startedAt = $now.ToString("yyyy-MM-dd HH:mm:ss")

$script:WorkerProc = $null
$script:Spawns = 0

function Stop-ResidentWorker {
    if ($null -eq $script:WorkerProc) { return }
    $p = $script:WorkerProc
    $script:WorkerProc = $null
    try {
        if (-not $p.HasExited) {
            try {
                $p.StandardInput.WriteLine('{"id":"bye","cmd":"shutdown"}')
                $p.StandardInput.Flush()
                $p.StandardInput.Close()
            } catch {}
            if (-not $p.WaitForExit(10000)) {
                try { $p.Kill() } catch {}
            }
        }
    } finally {
        try { $p.Dispose() } catch {}
    }
}

function Start-ResidentWorker {
    if ($null -ne $script:WorkerProc -and -not $script:WorkerProc.HasExited) { return }
    Stop-ResidentWorker
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $Py
    $workerArgs = "-u `"$Worker`" --eval-end $EvalEnd --idle-timeout 600 --max-batches $MaxBatches --max-cached-cols $MaxCachedCols"
    if ($RejectStyleDominated) {
        $workerArgs += " --reject-style-dominated"
    }
    $psi.Arguments = $workerArgs
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $false
    $psi.StandardInputEncoding = [System.Text.UTF8Encoding]::new($false)
    $psi.StandardOutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $psi.Environment["PYTHONPATH"] = $WorkRoot
    $psi.Environment["QUANT_ARTIFACTS_ROOT"] = $RepoRoot
    $psi.Environment["PYTHONIOENCODING"] = "utf-8"

    $p = [System.Diagnostics.Process]::Start($psi)
    $script:Spawns++
    $readyLine = $p.StandardOutput.ReadLine()
    if ([string]::IsNullOrWhiteSpace($readyLine)) {
        Stop-ResidentWorker
        throw "resident_probe exited before ready"
    }
    $ready = $readyLine | ConvertFrom-Json
    if ($ready.event -ne "ready") {
        Stop-ResidentWorker
        throw "resident_probe unexpected ready: $readyLine"
    }
    $script:WorkerProc = $p
    Write-Log "[overnight] worker ready pid=$($ready.pid) spawn=#$($script:Spawns) reject_style=$([bool]$RejectStyleDominated)"
}

function Test-SrdTcp {
    try {
        $c = [System.Net.Sockets.TcpClient]::new()
        $ar = $c.BeginConnect("www.srdcloud.cn", 443, $null, $null)
        $ok = $ar.AsyncWaitHandle.WaitOne(4000, $false) -and $c.Connected
        $c.Close()
        return [bool]$ok
    } catch { return $false }
}

function Append-RoundLog([hashtable]$Obj) {
    $line = ($Obj | ConvertTo-Json -Compress -Depth 5) + "`n"
    [System.IO.File]::AppendAllText($RoundsLog, $line, $Utf8NoBom)
}

$roundIdx = 0
if (Test-Path $RoundsLog) {
    $roundIdx = @(Get-Content $RoundsLog -Encoding utf8 | Where-Object { $_.Trim() }).Count
}
Write-Log "[overnight] start=$startedAt deadline=$($deadlineDt.ToString('yyyy-MM-dd HH:mm:ss')) eval_end=$EvalEnd resume_from=R$($roundIdx + 1) state_dir=$StateDir"

$netFailStreak = 0
$dshOutFile = Join-Path $StateDir "_cur_dsh_out.txt"
$probeOutFile = Join-Path $StateDir "_cur_probe_out.json"

try {
    while ($true) {
        if ((Get-Date) -ge $deadlineDt) {
            Write-Log "[overnight] reached deadline $Deadline, stopping."
            break
        }
        if ($MaxRounds -gt 0 -and $roundIdx -ge $MaxRounds) {
            Write-Log "[overnight] reached max_rounds=$MaxRounds, stopping."
            break
        }

        $roundIdx++
        if (-not (Test-SrdTcp)) {
            $netFailStreak++
            $sleepS = [Math]::Min(300, 60 * $netFailStreak)
            Write-Log "[overnight] R$('{0:d3}' -f $roundIdx) network down (www.srdcloud.cn:443), sleeping ${sleepS}s"
            Append-RoundLog @{ ts = (Get-Date).ToString("s"); round = $roundIdx; status = "network_down"; dsh_s = 0; eval_s = 0; total_s = 0 }
            $roundIdx--
            Start-Sleep -Seconds $sleepS
            continue
        }

        if ([string]::IsNullOrWhiteSpace($Arms) -and $NonPvOnly) {
    $Arms = "funda_quality_monthly,expect_analyst_monthly,event_holder_monthly"
}
$prepArgs = @($Helper, "prep", "--state-dir", $StateDir, "--round", "$roundIdx", "--items-per-round", "$ItemsPerRound", "--eval-end", $EvalEnd)
if (-not [string]::IsNullOrWhiteSpace($Arms)) { $prepArgs += @("--arms", $Arms) }
$prepJson = & $Py @prepArgs
        if ($LASTEXITCODE -ne 0) { throw "step helper prep failed rc=$LASTEXITCODE" }
        $prep = $prepJson | ConvertFrom-Json
        $prompt = [System.IO.File]::ReadAllText($prep.prompt_path, $Utf8NoBom)

        # Run dsh headless directly from pwsh in $env:TEMP (avoids Python-child EPERM on cordis.yml).
        $tDsh = [System.Diagnostics.Stopwatch]::StartNew()
        Push-Location $env:TEMP
        $dshRc = 0
        $dshText = ""
        try {
            $dshOutLines = & dsh headless $prompt 2>&1
            $dshRc = $LASTEXITCODE
            $dshText = ($dshOutLines | Out-String)
        } catch {
            $dshRc = 1
            $dshText = $_.Exception.Message
        } finally {
            Pop-Location
        }
        $tDsh.Stop()
        $dshS = [Math]::Round($tDsh.Elapsed.TotalSeconds, 2)
        [System.IO.File]::WriteAllText($dshOutFile, $dshText, $Utf8NoBom)

        if ($dshRc -ne 0) {
            $netFailStreak++
            $tail = ($dshText.Trim() -replace '\s+', ' ')
            if ($tail.Length -gt 240) { $tail = $tail.Substring($tail.Length - 240) }
            Write-Log "[overnight] R$('{0:d3}' -f $roundIdx) dsh_err_$dshRc arm=$($prep.arm) dsh=${dshS}s tail=$tail"
            Append-RoundLog @{ ts = (Get-Date).ToString("s"); round = $roundIdx; arm = $prep.arm; status = "dsh_err_$dshRc"; dsh_s = $dshS; eval_s = 0; total_s = $dshS; err_tail = $tail }
            Start-Sleep -Seconds ([Math]::Min(60, 10 * $netFailStreak))
            continue
        }

        $pfJson = & $Py $Helper preflight --state-dir $StateDir --dsh-out $dshOutFile --items-per-round $ItemsPerRound --arm $prep.arm --ast-max-overlap $AstMaxOverlap
        if ($LASTEXITCODE -ne 0) { throw "step helper preflight failed rc=$LASTEXITCODE" }
        $pf = $pfJson | ConvertFrom-Json
        if ($pf.n_parsed -eq 0) {
            $netFailStreak++
            $tail = ($dshText.Trim() -replace '\s+', ' ')
            if ($tail.Length -gt 240) { $tail = $tail.Substring($tail.Length - 240) }
            Write-Log "[overnight] R$('{0:d3}' -f $roundIdx) dsh_empty arm=$($prep.arm) dsh=${dshS}s tail=$tail"
            Append-RoundLog @{ ts = (Get-Date).ToString("s"); round = $roundIdx; arm = $prep.arm; status = "dsh_empty"; dsh_s = $dshS; eval_s = 0; total_s = $dshS; err_tail = $tail }
            Start-Sleep -Seconds ([Math]::Min(30, 5 * $netFailStreak))
            continue
        }
        $netFailStreak = 0

        $tEval = [System.Diagnostics.Stopwatch]::StartNew()
        $probeResults = @()
        $rssMb = ""
        if ($pf.n_passed_pf -gt 0) {
            $reqId = "r$roundIdx"
            $req = @{
                id = $reqId
                cmd = "eval_batch"
                eval_end = $EvalEnd
                label_days = [int]$prep.label_days
                candidates = @($pf.eval_items)
            } | ConvertTo-Json -Compress -Depth 6

            $respLine = $null
            for ($attempt = 1; $attempt -le 2; $attempt++) {
                try {
                    Start-ResidentWorker
                    $script:WorkerProc.StandardInput.WriteLine($req)
                    $script:WorkerProc.StandardInput.Flush()
                    $respLine = $script:WorkerProc.StandardOutput.ReadLine()
                    if ([string]::IsNullOrWhiteSpace($respLine)) { throw "empty response from resident_probe" }
                    break
                } catch {
                    Write-Log "[overnight] worker retry attempt=$attempt err=$($_.Exception.Message)"
                    Stop-ResidentWorker
                    if ($attempt -eq 2) { throw }
                }
            }
            $resp = $respLine | ConvertFrom-Json
            if (-not $resp.ok) {
                throw "resident_probe eval_batch failed: $($resp.error)"
            }
            $probeResults = @($resp.results)
            if ($null -ne $resp.rss_mb) { $rssMb = "$($resp.rss_mb)" }
            if ($resp.recycle) {
                Write-Log "[overnight] worker recycling after batch $($resp.batches) (rss=${rssMb}MB)"
                Stop-ResidentWorker
            }
        }
        $tEval.Stop()
        $evalS = [Math]::Round($tEval.Elapsed.TotalSeconds, 2)

        [System.IO.File]::WriteAllText($probeOutFile, (ConvertTo-Json -InputObject @($probeResults) -Depth 6), $Utf8NoBom)
        $recJson = & $Py $Helper record `
            --state-dir $StateDir --eval-end $EvalEnd --round $roundIdx --arm $prep.arm `
            --probe-out $probeOutFile --items-per-round $ItemsPerRound `
            --dsh-s $dshS --eval-s $evalS --rss-mb $rssMb --spawns $script:Spawns
        if ($LASTEXITCODE -ne 0) { throw "step helper record failed rc=$LASTEXITCODE" }
        $rec = $recJson | ConvertFrom-Json
        Write-Log "[overnight] R$('{0:d3}' -f $roundIdx) arm=$($prep.arm) pf=$($rec.n_passed_pf)/$($rec.n_cands) score=$($rec.score) dsh=${dshS}s eval=${evalS}s total=$($rec.total_s)s rss=${rssMb}MB"

        if ($AuditEvery -gt 0 -and ($roundIdx % $AuditEvery) -eq 0) {
            try {
                $tAud = [System.Diagnostics.Stopwatch]::StartNew()
                $apJson = & $Py $Helper audit-prep --state-dir $StateDir --round $roundIdx --eval-end $EvalEnd --log-path $LogFile
                if ($LASTEXITCODE -ne 0) { throw "audit-prep failed rc=$LASTEXITCODE" }
                $ap = $apJson | ConvertFrom-Json
                $auditPrompt = [System.IO.File]::ReadAllText($ap.audit_prompt_path, $Utf8NoBom)
                $auditOutFile = Join-Path $StateDir "_cur_audit_out.txt"
                Push-Location $env:TEMP
                $audText = ""
                try {
                    $audLines = & dsh headless $auditPrompt 2>&1
                    $audText = ($audLines | Out-String)
                } finally {
                    Pop-Location
                }
                [System.IO.File]::WriteAllText($auditOutFile, $audText, $Utf8NoBom)
                $arJson = & $Py $Helper audit-record --state-dir $StateDir --round $roundIdx --eval-end $EvalEnd --audit-out $auditOutFile
                if ($LASTEXITCODE -ne 0) { throw "audit-record failed rc=$LASTEXITCODE" }
                $ar = $arJson | ConvertFrom-Json
                $tAud.Stop()
                $audS = [Math]::Round($tAud.Elapsed.TotalSeconds, 2)
                Write-Log "[overnight] AUDIT R$('{0:d3}' -f $roundIdx) new_findings=$($ar.n_findings) total_findings=$($ar.total_findings) dyn_dead=$($ar.n_dynamic_dead_cols) audit_s=${audS}s"
                if ($SelfHeal -and $ar.n_findings -gt 0) {
                    $shPrepJson = & $Py $Helper self-heal-prep `
                        --state-dir $StateDir --worktree $WorkRoot --main-repo $RepoRoot `
                        --eval-end $EvalEnd --round $roundIdx --max-patches $MaxSelfHealPatches
                    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($shPrepJson)) {
                        $shPrep = $shPrepJson | ConvertFrom-Json
                        if ($shPrep.ready) {
                            $curPromptPath = $shPrep.prompt_path
                            for ($attempt = 1; $attempt -le $MaxSelfHealRetries; $attempt++) {
                                $healPrompt = [System.IO.File]::ReadAllText($curPromptPath, $Utf8NoBom)
                                Push-Location $WorkRoot
                                $patchRc = 0
                                try {
                                    $healLines = & dsh headless $healPrompt 2>&1
                                    $patchRc = $LASTEXITCODE
                                    [System.IO.File]::WriteAllText((Join-Path $StateDir "_cur_heal_out.txt"), ($healLines | Out-String), $Utf8NoBom)
                                } finally {
                                    Pop-Location
                                }
                                $verArgs = @(
                                    $Helper, "self-heal-verify",
                                    "--state-dir", $StateDir, "--worktree", $WorkRoot, "--main-repo", $RepoRoot,
                                    "--round", "$roundIdx", "--ctx-path", $shPrep.ctx_path,
                                    "--patch-rc", "$patchRc", "--attempt", "$attempt"
                                )
                                if ($attempt -lt $MaxSelfHealRetries) { $verArgs += "--keep-on-fail" }
                                $shVerJson = & $Py @verArgs
                                if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($shVerJson)) { break }
                                $sh = $shVerJson | ConvertFrom-Json
                                Write-Log "[overnight] SELF-HEAL R$('{0:d3}' -f $roundIdx) try=$attempt/$MaxSelfHealRetries id=$($sh.id) status=$($sh.status) healed=$($sh.healed) commit=$($sh.commit) task_d=$($sh.task_d_before)->$($sh.task_d_after)"
                                if ($sh.healed) {
                                    if ($sh.reload_required) {
                                        Write-Log "[overnight] SELF-HEAL HOT-RELOAD: stopping resident worker to load newly committed code"
                                        Stop-ResidentWorker
                                    }
                                    break
                                }
                                if (-not [string]::IsNullOrWhiteSpace($sh.retry_prompt_path)) {
                                    $curPromptPath = $sh.retry_prompt_path
                                    continue
                                }
                                break
                            }
                        }
                    }
                }
            } catch {
                Write-Log "[overnight] AUDIT R$('{0:d3}' -f $roundIdx) skipped err=$($_.Exception.Message)"
            }
        }
    }
} finally {
    Stop-ResidentWorker
    try {
        $repJson = & $Py $Helper report --state-dir $StateDir --eval-end $EvalEnd --report $Report --started-at $startedAt
        Write-Log "[overnight] DONE $repJson"
    } catch {
        Write-Log "[overnight] report err: $($_.Exception.Message)"
    }
}
