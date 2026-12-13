from __future__ import annotations

"""多因子自由组合配置的持久化与因子选项。

组合 = {因子名: 权重} + {因子名: 方向}。权重可为负（反向暴露），
方向 True 表示该因子买低（rank 翻转），False 表示买高。

因子清单统一来自 core.factor_registry（引擎因子注册表），
这里不再维护第二份因子列表。
"""

import json
import sys

from .atomicio import atomic_write_text
from .factor_registry import MA_CROSS_MAX, factor_options, is_engine_factor_name
from .store import DATA_DIR, STOCK_DIR


COMPOSITES_FILE = STOCK_DIR / "composites.json"


# 组合编辑器可用的因子选项（由引擎因子注册表派生，见 core.factor_registry）
FACTOR_OPTIONS: list[dict] = factor_options()


def load_composites() -> dict[str, dict]:
    if not COMPOSITES_FILE.exists():
        return {}
    try:
        data = json.loads(COMPOSITES_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError) as exc:
        # 纪律⑭：降级必须出声。此前这里静默回 {}，而 save_composite 会拿空字典
        # 覆盖整份文件 ⇒ 文件一旦损坏，下一次「保存」就把所有组合清零且无人知道。
        print(f"警告: 组合配置 {COMPOSITES_FILE} 读取失败（{exc}）——"
              "本次按「没有组合」处理，保存任意组合会覆盖整份文件，"
              "请先修好或备份该文件（缺陷 JS）。", file=sys.stderr)
        return {}


def save_composite(name: str, weights: dict, directions: dict | None = None) -> dict:
    if not name.strip():
        raise ValueError("组合名称不能为空")
    if not weights:
        raise ValueError("组合至少需要一个因子")
    # 保存处是用户输入因子名的唯一落点，必须在这里挡住拼错的名字（缺陷 JS）：
    # 否则坏名字被原子写进 composites.json，此后每次回测都在引擎深处报
    # 「未知因子: xxx」，而保存当时返回的是「成功」。
    weights_f: dict[str, float] = {}
    unknown: list[str] = []
    for key, value in weights.items():
        fname = str(key)
        if not is_engine_factor_name(fname):
            unknown.append(fname)
            continue
        try:
            weights_f[fname] = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"因子 {fname} 的权重不是数字: {value!r}") from None
    if unknown:
        raise ValueError(
            "未知因子: " + ", ".join(unknown)
            + "（组合成员只能是注册表因子，或参数合法的 "
            f"ma_cross{{fast}}_{{slow}}（1 <= fast < slow <= {MA_CROSS_MAX}）；"
            "可用清单见 GET /api/backtest/factors）")
    composites = load_composites()
    item = {
        "name": name.strip(),
        "weights": weights_f,
        "directions": {str(k): bool(v) for k, v in (directions or {}).items()},
    }
    composites[item["name"]] = item
    atomic_write_text(COMPOSITES_FILE, json.dumps(composites, ensure_ascii=False, indent=2))
    return item


def delete_composite(name: str) -> bool:
    composites = load_composites()
    if name not in composites:
        return False
    del composites[name]
    atomic_write_text(COMPOSITES_FILE, json.dumps(composites, ensure_ascii=False, indent=2))
    return True
