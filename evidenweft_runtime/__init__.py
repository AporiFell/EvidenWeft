"""EvidenWeft formal unified algorithm runtime (VisuReach IC-01)."""

from .capabilities import CAPABILITY_REGISTRY, EXPERIMENTAL_CAPABILITIES, STABLE_CAPABILITIES, CapabilitySpec, list_capabilities
from .clock import comparison_plan, digest, frame_id, probe_source, pt_from_frame_id, raster_stream, time_pool
from .dacf_amr import cumulative_mad, plan_dacf_gap, range_candidates, ranked_gaps, refine_amr_scope
from .indexing import ALL_DIMENSIONS, index_full_source, low_level_scan, resolve_visureach_runtime
from .relations import (
    COORDINATE_SCOPE,
    RELATION_OPTIONS,
    build_evolution,
    compute_relations,
    describe_groups,
    fit_point_support,
    link_observation,
    reference_model,
    relation_rows,
    source_tracks,
)
from .resampling import perform_exact_clock, resample_with_context
from .views import build_evidence_views
from .weights import (
    calibration_support,
    compose_three_valued,
    compute_attribute_weight,
    disjoint_carrier_weights,
    rooted_pairs_from_nominations,
    sample_references,
)

__all__ = [
    "ALL_DIMENSIONS",
    "CAPABILITY_REGISTRY",
    "COORDINATE_SCOPE",
    "CapabilitySpec",
    "EXPERIMENTAL_CAPABILITIES",
    "RELATION_OPTIONS",
    "STABLE_CAPABILITIES",
    "build_evidence_views",
    "build_evolution",
    "calibration_support",
    "comparison_plan",
    "compose_three_valued",
    "compute_attribute_weight",
    "compute_relations",
    "cumulative_mad",
    "describe_groups",
    "digest",
    "disjoint_carrier_weights",
    "fit_point_support",
    "frame_id",
    "index_full_source",
    "link_observation",
    "list_capabilities",
    "low_level_scan",
    "perform_exact_clock",
    "plan_dacf_gap",
    "probe_source",
    "pt_from_frame_id",
    "range_candidates",
    "ranked_gaps",
    "raster_stream",
    "reference_model",
    "refine_amr_scope",
    "relation_rows",
    "resample_with_context",
    "resolve_visureach_runtime",
    "rooted_pairs_from_nominations",
    "sample_references",
    "source_tracks",
    "time_pool",
]
