"""Deterministic counterfactual sensitivity and A/B test power/cost/timing analysis."""

from mizan.analysis.counterfactual import (
    Counterfactual,
    analyze_counterfactuals,
    format_counterfactual_sentences,
    max_tolerable_events,
    min_failing_events,
    validate_counterfactual_rationale,
)
from mizan.analysis.test_design import (
    DEFAULT_ALPHA,
    DEFAULT_MDE_REL_LIFT,
    DEFAULT_POWER,
    TestDesign,
    compute_two_proportion_sample_size,
    design_proposed_test,
    enrich_comparison_with_design,
    validate_test_design_arithmetic,
)

__all__ = [
    "Counterfactual",
    "DEFAULT_ALPHA",
    "DEFAULT_MDE_REL_LIFT",
    "DEFAULT_POWER",
    "TestDesign",
    "analyze_counterfactuals",
    "compute_two_proportion_sample_size",
    "design_proposed_test",
    "enrich_comparison_with_design",
    "format_counterfactual_sentences",
    "max_tolerable_events",
    "min_failing_events",
    "validate_counterfactual_rationale",
    "validate_test_design_arithmetic",
]
