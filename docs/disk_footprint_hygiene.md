# 磁盘占用卫生（2026-12-12 基线）

本仓库跑 7 年面板 + 因子挖掘 + ML 组合 + 多 agent worktree，磁盘增长有三个固定来源：
**可重建缓存按签名爆炸**、**备份快照从不清理**、**worktree 各自物化一份数据和缓存**。
本文记录实测口径、已落地的工具与周流程，避免重复踩坑。

> 本文只管「非分钟线」部分。分钟线数据（`data/quant_dataset/{1min,5min,...}` 共 96.4 GB）
> 是核心输入，按用户口径**不动**。

## 1. 实测基线

| 时点 | 真实占用 | 文件数 | D 盘可用 |
|---|---|---|---|
| 清理前 | 164.85 GB | 559,815 | 161.9 GB |
| 清理后 | **124.78 GB** | 509,318 | **201.8 GB** |

单次回收 **39.9 GB**（脚本清理 33.51 + 日志归档 0.93 + parsed_v2 1.98 + worktree 2.90 + git gc 0.06）。

清理后构成：

| 项 | GB | 说明 |
|---|---|---|
| `data` | 103.95 | 分钟线 96.4（不动）+ day 1.21 + research_reports 3.8 + pg_parquet 1.26 + stock 0.75 |
| `artifacts` | 14.46 | panel 缓存 11.92（2 个签名）+ alphaagent 2.52 |
| `CNEquity` | 2.83 | 外部数据湖 |
| `.venv` | 2.27 | 依赖 |
| `logs` | 0.36 | 归档后（原 1.27） |
| `.worktrees` | 0.20 | 仅剩 3 个未合并分支 |

## 2. 先量准：junction 会造成 124 GB 的假占用

多 agent 惯例是给额外 worktree 挂 junction 共享大目录。任何普通递归都会跟着走进去重复计数：

```
直接递归                       289.43 GB   ← 假的
跳过 reparse point 后          164.85 GB   ← 真实
```

判据：reparse tag `0xA0000003`（junction）/ `0xA000000C`（symlink），Python 3.12 另有
`os.path.isjunction`。**体检一律用 `scripts/disk_report.py`**，不要用资源管理器属性或不带过滤的 `du`。

## 3. 四类可回收（已实测）

| 类别 | 位置 | 阈值/判据 | 实测回收 |
|---|---|---|---|
| 备份快照 | `artifacts/alphaagent/research_memory.db.*`、`factorzoo/*.bak-*`、`data/backup/sync_backup` | 只留最新 1 份；旧库快照不是数据源 | 8.71 GB |
| 历史实验 | `artifacts/ablation_*/`、`memory_ablation_*/`、`annual_champion_probe/`、`bench/*/intraday_*` | 一次性实验产物，结论已进 docs | 3.94 GB |
| 可再生缓存 | `factor_value_cache/`、`harness_runs/base_features_cache.parquet`、panel 冗余签名、`*/tail_stage2.pkl` | 能重算且重算成本 < 长期占用 | 20.54 GB |
| 临时残留 | `pytest-of-zhoubw/`、`.pytest_cache/`、`tmp*/`、根目录 `_*.json` | 无引用 | 0.32 GB |

### panel 缓存是最大单一来源

缓存签名 = `start + end + include_fundamentals + keep_columns`，任何一项不同都会**另建一份**。
实测曾有 8 个签名 / 23.69 GB。收敛规则：

- 保留 **funda=True 中 start 最早**的一份（全历史主缓存 `d0ce05c8`，2019-10-01~ 232 列 3.32 GB）；
- 保留 **funda=False 中覆盖最广**的一份（`7b41f8f2`，3.67 GB）；
- 其余子区间签名全部可删（请求命中是看覆盖区间，不看精确相等）。

`scripts/clean_panel_cache.py` 已内置这套保护（`_protected_stems`，按 meta.json 的 start/end 排序），
即便 `--keep 1` 也不会误删主缓存。

### 日志压缩比 14.6x

`logs/factor_mining/ui/<run_id>/` 的 JSONL 轨迹单 run 几 MB~十几 MB，跑几个月就是 1 GB 级。
`scripts/log_archive.py --days 30` 把冷 run 打成单个 `tar.xz`：实测 279 个 run / 995.3 MB → 68.4 MB。
manifest JSON 记录每个 run 在哪份归档里，解包即还原 `ui/<run_id>/`。

## 4. 工具

| 工具 | 用途 |
|---|---|
| [`scripts/disk_report.py`](../scripts/disk_report.py) | 真实占用体检（跳过 junction，列链接清单） |
| [`scripts/clean_panel_cache.py`](../scripts/clean_panel_cache.py) | panel 缓存按 schema 保留最新 N 份 + 自动保护主缓存 |
| [`scripts/log_archive.py`](../scripts/log_archive.py) | 冷 run 日志归档 tar.xz |
| [`scripts/worktree.ps1`](../scripts/worktree.ps1) | `-Action new` 建 worktree 并自动挂共享 junction；`-Action links` 补挂；`-Action prune` 删已合并且干净的 worktree |

周流程（每 1~2 周一次，全程只读 + 一步删除，均可先 dry-run）：

```powershell
cd D:\Quant\quant_ui
D:\Quant\quant_ui\.venv\Scripts\python.exe scripts\disk_report.py            # 1. 体检，看谁变大了
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\worktree.ps1 -Action prune          # 2. 看能删哪些 worktree
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\worktree.ps1 -Action prune -Apply   # 3. 确认后删
D:\Quant\quant_ui\.venv\Scripts\python.exe scripts\clean_panel_cache.py --keep 2 --apply        # 4. panel 缓存收敛
D:\Quant\quant_ui\.venv\Scripts\python.exe scripts\log_archive.py --days 30 --apply             # 5. 冷日志归档
git gc --prune=now                                                          # 6. 清 git 孤儿对象
```

## 5. 坑（都是这次真踩的）

1. **`git worktree remove` 不处理 junction**：删掉注册和 git 管理内容后，原地留下只含 junction
   的空壳目录（main-merge 留了 6 个）。必须再逐个 `cmd /c rmdir <junction>`（不带 `/s`，
   只删链接）再删空目录 —— `worktree.ps1 -Action prune` 的 `Remove-JunctionShell` 就是干这个。
2. **绝不要对含 junction 的目录跑 `Remove-Item -Recurse` / `shutil.rmtree`**：会进入目标删真数据。
3. **PS 5.1 按 GBK 解码 `.ps1`**：UTF-8 **无 BOM** 的中文注释/字符串会把解析器干崩
   （报 `Unexpected token ')'`、`The '<' operator is reserved`）。本仓库 `.ps1` 一律存 **UTF-8 with BOM**，
   改完用 `read_bytes()[:3] == b'\xef\xbb\xbf'` 校验。
4. **`param()` 默认值里 `$PSScriptRoot` 可能为空**（`-File` 调用时），`Split-Path -Parent` 直接报错。
   默认值留空，在脚本体内再取。
5. **`Get-ChildItem -Recurse` 统计体积会跟随 junction**，一个挂满链接的 worktree 会显示 127 GB。
   统计要么用 `disk_report.py`，要么显式栈 + `$_.LinkType` 跳过。

## 6. 试过但收益不足，不做

| 手段 | 结论 |
|---|---|
| NTFS 压缩（`compact /c`） | parquet/PDF 无效；只剩 0.36 GB 日志，压缩收益 <100 MB |
| Windows 重复数据删除 | Win11 家庭/专业版无该角色，不适用 |
| 硬链接去重 | 备份类重复文件已按上文删除，剩余无同尺寸重复组（实测 7 组、合计 <1 MB） |
| 删除 `.venv` | 2.27 GB，重建成本高于收益 |

## 7. 分钟线（用户口径：不动）

留给以后参考：`1min` 68.14 GB / `5min` 16.30 / `15min` 6.42 / `30min` 3.73 / `60min` 1.82 / `day` 1.21。
全仓代码只消费 `1min` 与 `5min`（`CNEquity/src/cnequity/external/minute_bars_local.py`）；
`15/30/60min` 零引用。真要瘦身，是「删派生档 + 改 loader 从 1min 重采样」，不是压缩问题。
