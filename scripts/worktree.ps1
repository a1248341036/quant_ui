# worktree 生命周期管理（磁盘卫生 + 共享布局）
#
# 背景：本仓库常态多 agent 并行，worktree 一多就各自物化一份 data/panel 缓存，
# 单个 main-merge 曾占 2.9GB（其中 panel/data 靠 junction 共享后才有这个数，
# 不共享的话是 127GB —— 见 docs/disk_footprint_hygiene.md）。
#
# 两个动作：
#   -Action new   新建 worktree，并自动把大目录 junction 到主工作区（省一份全量副本）
#   -Action links 给已有 worktree 补挂共享链接（幂等，已存在则跳过）
#   -Action prune 列出/删除「分支已合并且工作区干净」的 worktree（缺省只打印）
#
# 用法：
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\worktree.ps1 -Action new -Name feat-foo
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\worktree.ps1 -Action links -Name main-merge
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\worktree.ps1 -Action prune          # dry-run
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\worktree.ps1 -Action prune -Apply    # 真删
param(
    [Parameter(Mandatory)][ValidateSet('new', 'links', 'prune')][string]$Action,
    [string]$Name,
    [string]$Ref = 'main',
    [switch]$Apply,
    [string]$RepoRoot = ''      # 留空则自动取脚本所在仓库根（param 默认值里 $PSScriptRoot 在 -File 调用时为空的坑）
)
$ErrorActionPreference = 'Stop'
if (-not $RepoRoot) {
    $RepoRoot = if ($PSScriptRoot) { Split-Path -Parent $PSScriptRoot } else { (Get-Location).Path }
}

# 只挂「体积大 + 已被 gitignore + 各 worktree 无需独立内容」的路径。
# 判据：.gitignore 里有 data/、artifacts/、logs/、static/node_modules/、CNEquity/data/，
# 所以 junction 不会污染 git status。
$ShareLinks = @(
    @{ Rel = 'data\quant_dataset';            Kind = 'dir' },
    @{ Rel = 'data\pg_parquet';               Kind = 'dir' },
    @{ Rel = 'artifacts\panel';               Kind = 'dir' },
    @{ Rel = 'artifacts\alphaagent\factorzoo'; Kind = 'dir' },
    @{ Rel = 'logs\factor_mining\ui';         Kind = 'dir' },
    @{ Rel = 'static\node_modules';           Kind = 'dir' },
    @{ Rel = 'CNEquity\data';                 Kind = 'dir' },
    @{ Rel = 'data\pred_demo.parquet';        Kind = 'file' }
)

function New-ShareLinks([string]$Worktree) {
    foreach ($l in $ShareLinks) {
        $src = Join-Path $RepoRoot $l.Rel
        $dst = Join-Path $Worktree $l.Rel
        if (-not (Test-Path $src)) { Write-Host "  跳过（主工作区无此项）: $($l.Rel)"; continue }
        if (Test-Path $dst) {
            $item = Get-Item $dst -Force
            if ($item.LinkType) { Write-Host "  已链接，跳过: $($l.Rel)"; continue }
            $real = Get-ChildItem -LiteralPath $dst -Force -ErrorAction SilentlyContinue
            if ($real) { Write-Host "  跳过（worktree 内已有真实内容，不覆盖）: $($l.Rel)"; continue }
            Remove-Item $dst -Force
        }
        $parent = Split-Path -Parent $dst
        if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
        if ($l.Kind -eq 'dir') {
            New-Item -ItemType Junction -Path $dst -Target $src | Out-Null
        } else {
            New-Item -ItemType HardLink -Path $dst -Target $src | Out-Null
        }
        Write-Host "  链接: $($l.Rel)"
    }
}

function Get-RealSize([string]$Path) {
    # 真实占用：跳过 junction/symlink 本身（否则会把主工作区的 data/panel 重复算一遍，
    # 一个挂满链接的 worktree 会显示成 127GB）。用显式栈而不是 Get-ChildItem -Recurse。
    $total = [long]0
    $stack = [System.Collections.Generic.Stack[string]]::new()
    $stack.Push($Path)
    while ($stack.Count -gt 0) {
        $cur = $stack.Pop()
        foreach ($i in (Get-ChildItem -LiteralPath $cur -Force -ErrorAction SilentlyContinue)) {
            if ($i.LinkType) { continue }
            if ($i.PSIsContainer) { $stack.Push($i.FullName) } else { $total += $i.Length }
        }
    }
    return $total
}

function Remove-JunctionShell([string]$Path) {
    # git worktree remove 不会处理 junction：它删掉 git 管理的内容后，会在原地留下
    # 只含 junction 的空壳目录（2026-12-12 实测：main-merge 移除注册后仍剩 6 个 junction 容器）。
    # 这里先移除 reparse point 本身（cmd 的 rmdir 不带 /s，只删链接、不进入目标），再删空目录。
    if (-not (Test-Path $Path)) { return }
    $juncs = Get-ChildItem -LiteralPath $Path -Recurse -Force -Directory -ErrorAction SilentlyContinue |
             Where-Object { $_.LinkType -in @('Junction', 'SymbolicLink') } |
             Sort-Object { $_.FullName.Length } -Descending
    foreach ($j in $juncs) { & cmd /c rmdir "$($j.FullName)" 2>$null | Out-Null }
    Remove-Item -LiteralPath $Path -Recurse -Force -ErrorAction SilentlyContinue
}

switch ($Action) {
    'new' {
        if (-not $Name) { throw "-Action new 需要 -Name <分支名>" }
        $wt = Join-Path $RepoRoot ".worktrees\$Name"
        if (Test-Path $wt) { throw "目录已存在: $wt" }
        & git -C $RepoRoot worktree add -b $Name $wt $Ref
        if ($LASTEXITCODE -ne 0) { throw "git worktree add 失败 (exit $LASTEXITCODE)" }
        Write-Host "[links] 挂载共享大目录..."
        New-ShareLinks $wt
        Write-Host "完成: $wt （分支 $Name）"
    }
    'links' {
        if (-not $Name) { throw "-Action links 需要 -Name <worktree 目录名>" }
        $wt = Join-Path $RepoRoot ".worktrees\$Name"
        if (-not (Test-Path $wt)) { throw "worktree 不存在: $wt" }
        New-ShareLinks $wt
    }
    'prune' {
        $lines = & git -C $RepoRoot worktree list --porcelain
        $wts = @()
        $cur = @{}
        foreach ($line in $lines) {
            if ($line -like 'worktree *') { $cur = @{ Path = $line.Substring(9) }; $wts += , $cur }
            elseif ($line -like 'branch *') { $cur.Branch = ($line.Substring(7) -replace '^refs/heads/', '') }
            elseif ($line -like 'detached') { $cur.Branch = '(detached)' }
        }
        $main = $wts[0].Path
        $freed = 0
        foreach ($w in $wts | Select-Object -Skip 1) {
            $p = $w.Path
            if (-not (Test-Path $p)) { Write-Host "残留注册（目录已不存在）: $p —— 可 worktree prune"; continue }
            $branch = $w.Branch
            $merged = $false
            if ($branch -and $branch -ne '(detached)') {
                $mergedList = & git -C $RepoRoot branch --merged main --format='%(refname:short)'
                $merged = $mergedList -contains $branch
            }
            $dirty = (& git -C $p status --porcelain 2>$null | Measure-Object).Count
            $sz = Get-RealSize $p
            $tag = if (-not $merged) { 'KEEP 未合并' } elseif ($dirty -gt 0) { "KEEP 有未提交 $dirty 项" } else { 'REMOVE-ABLE' }
            Write-Host ("{0,-16} {1,-16} {2,8:N0} MB  {3}" -f $branch, (Split-Path -Leaf $p), ($sz / 1MB), $tag)
            if ($tag -eq 'REMOVE-ABLE') {
                if ($Apply) {
                    & git -C $RepoRoot worktree remove $p
                    if ($LASTEXITCODE -eq 0) {
                        Remove-JunctionShell $p    # git 不管 junction，残留空壳要自己拆
                        $freed += $sz
                        Write-Host "  removed"
                    }
                    else { Write-Host "  remove 失败 (exit $LASTEXITCODE)" }
                }
            }
        }
        if (-not $Apply) { Write-Host "`n（dry-run；加 -Apply 删除标记为 REMOVE-ABLE 的项）" }
        else { Write-Host ("`n已删除，回收约 {0:N0} MB" -f ($freed / 1MB)) ; & git -C $RepoRoot worktree prune }
    }
}
