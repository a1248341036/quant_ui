"""ML 因子组合（stacking）：因子池 → 截面特征 → walk-forward 模型 → 组合分数。

时间隔离契约：组合模型的训练/OOS 只允许使用 ``mining_end`` 之后的样本
（挖掘循环对 train/val 窗口的反复反馈会让入库因子 IC 幸存者偏差），
``mining_end`` 之前的窗口仅用于衰减对照表。

groups 子模块：面感知分组与组合（候选因子按数据源组分层合成，N 组泛化，
不按组名写死行为；N=1/N=2 退化为单组/双组方案）。
"""
from .dataset import (
    FactorEntry,
    StackingDataset,
    build_dataset_from_values,
    build_stacking_dataset,
    compute_quality_scores,
    collect_factor_entries,
    daily_spearman_ic,
    decay_table,
    forward_return_label,
    materialize_entries,
    transform_factor_values,
)
from .groups import (
    UNFACETED_GROUP,
    FacetGroupPolicy,
    apply_weights,
    assign_groups,
    blend_weights,
    daily_zscore,
    derive_blend_horizon,
    derive_group,
    group_horizon,
    group_scores,
    parse_label_days,
)
from .model import (
    EMBARGO_DAYS_DEFAULT,
    make_model,
    fit_predict_walkforward,
    walk_forward_splits,
)
from .split_fusion import (
    FrequencyGroupResult,
    blend_group_scores,
    build_frequency_folds,
    build_group_datasets,
    per_frequency_payload,
    split_factor_groups,
    train_frequency_model,
)
from .serve import (
    GroupModel,
    ServedModel,
    blend_group_scores_fixed,
    fit_served_model,
    load_served_model,
    predict_served,
    resolve_latest_served_model,
    save_served_model,
    to_pred_frame,
    wma_smooth_scores,
)

__all__ = [
    "FactorEntry",
    "StackingDataset",
    "build_dataset_from_values",
    "build_stacking_dataset",
    "compute_quality_scores",
    "collect_factor_entries",
    "daily_spearman_ic",
    "decay_table",
    "forward_return_label",
    "materialize_entries",
    "transform_factor_values",
    "UNFACETED_GROUP",
    "FacetGroupPolicy",
    "apply_weights",
    "assign_groups",
    "blend_weights",
    "daily_zscore",
    "derive_blend_horizon",
    "derive_group",
    "group_horizon",
    "group_scores",
    "parse_label_days",
    "make_model",
    "fit_predict_walkforward",
    "walk_forward_splits",
    "EMBARGO_DAYS_DEFAULT",
    "FrequencyGroupResult",
    "blend_group_scores",
    "build_frequency_folds",
    "build_group_datasets",
    "per_frequency_payload",
    "split_factor_groups",
    "train_frequency_model",
    "GroupModel",
    "ServedModel",
    "blend_group_scores_fixed",
    "fit_served_model",
    "load_served_model",
    "predict_served",
    "resolve_latest_served_model",
    "save_served_model",
    "to_pred_frame",
    "wma_smooth_scores",
]
