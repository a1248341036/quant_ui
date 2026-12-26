"""RSI 挖掘核心守卫：policy / sandbox / preflight / fitness。"""
from __future__ import annotations

from alphaagent.factor.mining.rsi.archive import TrajectoryArchive, dedup_key
from alphaagent.factor.mining.rsi.bandit import DEFAULT_ARMS, ArmBandit, route_field_horizon
from alphaagent.factor.mining.rsi.fitness import (
    FitnessConfig,
    score_batch,
    should_keep,
)
from alphaagent.factor.mining.rsi.policy import (
    EVOLVABLE_PREFIXES,
    FROZEN_FILES,
    FROZEN_PREFIXES,
    META_EVOLVABLE_CODE_FILES,
    META_EVOLVABLE_GENOME_PREFIX,
    VISIBLE_END_MAX,
    PolicyViolation,
    assert_visible_window,
    is_evolvable,
    is_frozen,
    is_meta_evolvable,
    normalize_relpath,
    validate_paths,
)
from alphaagent.factor.mining.rsi.preflight import (
    legal_operators,
    preflight_batch,
    preflight_dsl,
)
from alphaagent.factor.mining.rsi.reducer import (
    format_observation_text,
    reduce_observation,
)
from alphaagent.factor.mining.rsi.harness_spec import (
    GENOME_FILES,
    default_genome_dir,
    load_genome,
    spec_fingerprint,
    validate_genome,
)
from alphaagent.factor.mining.rsi.meta_bench import (
    evaluate_harness,
    format_meta_diagnosis,
)
from alphaagent.factor.mining.rsi.meta_loop import (
    MetaArchive,
    meta_code_fingerprint,
    run_meta_step,
)
from alphaagent.factor.mining.rsi.sandbox import GitSandbox
from alphaagent.factor.mining.rsi.runner import run_rsi_round
from alphaagent.factor.mining.rsi.probe_adapter import (
    load_gate8_results,
    make_dgate_probe8_evaluator,
    make_file_evaluator,
)

__all__ = [
    "DEFAULT_ARMS",
    "EVOLVABLE_PREFIXES",
    "FitnessConfig",
    "FROZEN_FILES",
    "FROZEN_PREFIXES",
    "GENOME_FILES",
    "GitSandbox",
    "ArmBandit",
    "META_EVOLVABLE_CODE_FILES",
    "META_EVOLVABLE_GENOME_PREFIX",
    "MetaArchive",
    "PolicyViolation",
    "TrajectoryArchive",
    "VISIBLE_END_MAX",
    "assert_visible_window",
    "default_genome_dir",
    "dedup_key",
    "evaluate_harness",
    "format_meta_diagnosis",
    "format_observation_text",
    "is_evolvable",
    "is_frozen",
    "is_meta_evolvable",
    "legal_operators",
    "load_genome",
    "load_gate8_results",
    "make_dgate_probe8_evaluator",
    "make_file_evaluator",
    "meta_code_fingerprint",
    "normalize_relpath",
    "preflight_batch",
    "preflight_dsl",
    "reduce_observation",
    "run_rsi_round",
    "run_meta_step",
    "route_field_horizon",
    "score_batch",
    "should_keep",
    "spec_fingerprint",
    "validate_genome",
    "validate_paths",
]
