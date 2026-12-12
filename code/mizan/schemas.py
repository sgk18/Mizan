"""Frozen Pydantic contracts for Mizan (Wave 0).

All inter-team interfaces conform to these models. Do not modify without Tech Lead sign-off.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


StatusLiteral = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    success_event: str
    outcome_value_usd: Optional[float] = None
    incentive_cost_usd: Optional[float] = None
    secondary_metric: str
    secondary_operator: Literal["<=", "<", ">=", ">"]
    secondary_limit_pct: float


class Brief(BaseModel):
    model_config = ConfigDict(extra="forbid")

    campaign_id: str
    title: str
    goal: str
    audience: str
    primary_metric_desc: str
    qualifying_outcome_desc: str
    total_budget_usd: float
    testing_allowance_usd: Optional[float] = None
    decision_deadline_text: str


class ScopeInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope_id: str
    case_id: Optional[str] = None
    country: str
    region: Optional[str] = None
    audience: str
    platform: str
    channel: str
    device: Optional[str] = None
    os: Optional[str] = None
    language: Optional[str] = None
    age_band: Optional[str] = None
    eligible: Optional[bool] = None
    max_spend_usd: Optional[float] = None


class DeliveryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    delivery_id: str
    scope_id: str
    ad_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: Optional[int] = None
    video_starts: Optional[int] = None
    spend_usd: float
    outcome_count: Optional[int] = None
    outcome_status: StatusLiteral = "unavailable"
    outcome_report_id: Optional[str] = None
    outcome_settles_on: Optional[str] = None
    secondary_numerator: Optional[int] = None
    secondary_denominator: Optional[int] = None
    secondary_window_days: Optional[int] = None
    secondary_status: StatusLiteral = "unavailable"
    secondary_report_id: Optional[str] = None
    secondary_settles_on: Optional[str] = None


class OutcomeSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: Optional[int] = None
    status: StatusLiteral
    report_ids: list[str] = Field(default_factory=list)
    settles_on: Optional[str] = None
    measurement_definition: Optional[str] = None


class SecondarySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric: str
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    window_days: Optional[int] = None
    value_pct: Optional[float] = None
    status: StatusLiteral
    report_ids: list[str] = Field(default_factory=list)
    settles_on: Optional[str] = None
    operator: Literal["<=", "<", ">=", ">"]
    limit_pct: float
    meets_limit: Optional[bool] = None


class OptionCaps(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope_max_usd: Optional[float] = None
    ad_max_usd: Optional[float] = None
    capacity_units: Optional[int] = None
    ad_limit_ids: list[str] = Field(default_factory=list)
    limit_reason: Optional[str] = None


class OptionStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_id: str
    scope_id: str
    ad_source: Literal["campaign", "peer"]
    brand: str
    eligible: bool
    spend_usd: float
    impressions: int
    clicks: int
    interactions: Optional[int] = None
    video_starts: Optional[int] = None
    deliveries: list[DeliveryRecord] = Field(default_factory=list)
    pending_delivery_ids: list[str] = Field(default_factory=list)
    outcome: OutcomeSummary
    secondary: SecondarySummary
    caps: OptionCaps
    source_ids: list[str] = Field(default_factory=list)


class ABTestArm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comparison_id: str
    arm_id: str
    delivery_ids: list[str] = Field(default_factory=list)
    ad_ids: list[str] = Field(default_factory=list)
    scope_ids: list[str] = Field(default_factory=list)
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str
    spend_usd: float
    qualifying_outcomes: Optional[int] = None
    outcome_status: StatusLiteral
    secondary_numerator: Optional[int] = None
    secondary_denominator: Optional[int] = None
    secondary_rate_pct: Optional[float] = None
    secondary_status: StatusLiteral
    meets_limit: Optional[bool] = None
    report_ids: list[str] = Field(default_factory=list)


class ABComparisonRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comparison_id: str
    reported_on: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    isolates_creative: bool = False
    arms: list[ABTestArm] = Field(default_factory=list)


class VideoSegmentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    segment_report_id: str
    delivery_id: str
    ad_id: str
    scope_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: Optional[int] = None
    reported_on: str


class Snapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request: Request
    brief: Optional[Brief] = None
    scopes: list[ScopeInfo] = Field(default_factory=list)
    options: list[OptionStats] = Field(default_factory=list)
    peer_options: list[OptionStats] = Field(default_factory=list)
    ab_tests: list[ABComparisonRecord] = Field(default_factory=list)
    video_segments: list[VideoSegmentRecord] = Field(default_factory=list)
    all_source_ids: list[str] = Field(default_factory=list)


class TestPricing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arm_cost_usd: Optional[float] = None
    num_arms: int = 2
    one_time_fees_usd: float = 0.0
    delivery_days: Optional[int] = None
    reporting_days: Optional[int] = None


class DemandFlags(BaseModel):
    model_config = ConfigDict(extra="forbid")

    creative_brief: bool = False
    proposed_test: bool = False
    forecast: bool = False
    clarifications: bool = False


class ConstraintSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    excluded_scopes: list[str] = Field(default_factory=list)
    excluded_ads: list[str] = Field(default_factory=list)
    included_scopes: Optional[list[str]] = None
    included_ads: Optional[list[str]] = None
    counting_notes: Optional[str] = None
    custom_scope_caps: dict[str, float] = Field(default_factory=dict)
    custom_ad_caps: dict[str, float] = Field(default_factory=dict)
    ad_outcome_values: dict[str, float] = Field(default_factory=dict)
    indivisible_options: list[str] = Field(default_factory=list)
    max_selected_options: Optional[int] = None
    floor_projected_outcomes: bool = False
    reserve_full_budget: bool = False
    test_pricing: Optional[TestPricing] = None
    test_deadline: Optional[str] = None
    demands: DemandFlags = Field(default_factory=DemandFlags)


class ScopeRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope_id: str


class AllocationLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float


class SolverAllocationDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str
    scope_id: str
    allocation_usd: float
    reason_code: Literal["best_cost", "best_net_value", "max_outcomes", "capacity_bound", "scope_bound", "budget_bound"]
    binding_constraint: str


class SolverResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allocations: list[AllocationLine] = Field(default_factory=list)
    details: list[SolverAllocationDetail] = Field(default_factory=list)
    unallocated_budget_usd: float
    objective_value: Optional[float] = None
    sensitivity_notes: list[str] = Field(default_factory=list)


class PrimaryMetricOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    value: Optional[float] = None
    unit: str
    status: StatusLiteral


class SecondaryMetricOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    value: Optional[float] = None
    unit: str
    status: StatusLiteral
    operator: Literal["<=", "<", ">=", ">"]
    limit: float
    meets_limit: Optional[bool] = None
    numerator: Optional[int] = None
    denominator: Optional[int] = None


class DecisionMetricEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str
    scope: ScopeRef
    spend_usd: Optional[float] = None
    qualifying_outcomes: Optional[int] = None
    primary: PrimaryMetricOutput
    secondary: SecondaryMetricOutput


class CreativeRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ComparisonEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class EvidenceRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    detail: str


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    allocations: list[AllocationLine] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics: list[DecisionMetricEntry] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendation] = Field(default_factory=list)
    comparisons: list[ComparisonEntry] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    rationale: str
    degraded: bool = False
    degraded_reason: Optional[str] = None


class OutputRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    allocations_json: str
    unallocated_budget_usd: str
    decision_metrics_json: str
    creative_recommendations_json: str
    comparisons_json: str
    evidence_refs_json: str
    rationale: str


class Trace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    started_at: str
    finished_at: Optional[str] = None
    degraded: bool = False
    degraded_reason: Optional[str] = None
    steps: list[dict[str, Any]] = Field(default_factory=list)
    llm_calls: list[dict[str, Any]] = Field(default_factory=list)
    creative_observations: dict[str, Any] = Field(default_factory=dict)
    total_input_tokens: int = 0
    total_output_tokens: int = 0


class SceneObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_ms: int
    end_ms: int
    what_is_shown: str
    people: Optional[str] = None
    product_visibility: Optional[str] = None
    setting: Optional[str] = None


class OnScreenTextObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_ms: int
    end_ms: Optional[int] = None
    exact_text: str


class CreativeDescription(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_sha256: str
    media_path: str
    media_type: Literal["image", "video"]
    scenes: list[SceneObservation] = Field(default_factory=list)
    on_screen_text: list[OnScreenTextObservation] = Field(default_factory=list)
    opening_shot: str = ""
    first_product_demo_ms: Optional[int] = None
    cta_visible_ms: Optional[int] = None
    claims_made: list[str] = Field(default_factory=list)
    detected_language: Optional[str] = None
    injection_flag: bool = False
    injection_details: Optional[str] = None
    prompt_version: str = "v1"
