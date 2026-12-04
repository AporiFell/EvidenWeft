"""Explicit capability registry separating stable formal runtime vs. experimental abilities."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CapabilitySpec:
    id: str
    status: str  # "stable" | "experimental"
    requires_agent_validation: bool
    summary: str
    limits: str
    entry: str

    def to_dict(self) -> dict:
        return asdict(self)


STABLE_CAPABILITIES: tuple[CapabilitySpec, ...] = (
    CapabilitySpec(
        id="full_source_clock",
        status="stable",
        requires_agent_validation=False,
        summary="Exact FFprobe/FFmpeg source PTS clock probing, SHA-256 binding, and passthrough raster decoding.",
        limits="Requires monotonic source PTS and valid container duration.",
        entry="evidenweft_runtime.clock.probe_source",
    ),
    CapabilitySpec(
        id="d1_d6_nomination",
        status="stable",
        requires_agent_validation=False,
        summary="Independent D1-D6 nomination scanning over full-source clocks or sampled pools with per-dimension disable switches.",
        limits="Disabled dimensions drop only that dimension without altering other channels.",
        entry="evidenweft_runtime.indexing.index_full_source",
    ),
    CapabilitySpec(
        id="r0_local_pair",
        status="stable",
        requires_agent_validation=False,
        summary="CR-01 near-span two-point distance change measurement after static median translation subtraction.",
        limits="Tracks two image-plane points; does not assert physical object identity.",
        entry="evidenweft_runtime.relations.fit_point_support",
    ),
    CapabilitySpec(
        id="r3_coherent_group",
        status="stable",
        requires_agent_validation=False,
        summary="CR-02 LK/SIFT motion-coherent group clustering and image-plane relative group motion.",
        limits="Image-plane group relations only; physical identity remains unknown.",
        entry="evidenweft_runtime.relations.compute_relations",
    ),
    CapabilitySpec(
        id="r4_validated_reference",
        status="stable",
        requires_agent_validation=False,
        summary="CR-02 held-out validated global/local background reference compensation for group relations.",
        limits="Unresolved when held-out coverage/error gates fail; keeps image-plane fallback.",
        entry="evidenweft_runtime.relations.reference_model",
    ),
    CapabilitySpec(
        id="e_discrete_evolution",
        status="stable",
        requires_agent_validation=False,
        summary="CR-03 intermediate-raster witnessed linking of R3/R4 observations across shared real PTS.",
        limits="Continuous behavior between sampled observations remains explicit unknown; double non-env unvalidated on real footage.",
        entry="evidenweft_runtime.relations.build_evolution",
    ),
    CapabilitySpec(
        id="figure1_figure2_links",
        status="stable",
        requires_agent_validation=False,
        summary="Source-bound Figure 1/Figure 2 evidence links, catalog/index/manifest/wave/routes serialization.",
        limits="Metadata routes never auto-attach images.",
        entry="evidenweft_runtime.relations.link_observation",
    ),
    CapabilitySpec(
        id="context_resampling",
        status="stable",
        requires_agent_validation=False,
        summary="CR-06 cross-dimension, sparse-sequence (max_gap_s), and range-scoped re-measurement on A -> B preserving A and fallbacks.",
        limits="Sparse recomputation alters neighborhood eligibility and records explicit None/unknown states.",
        entry="evidenweft_runtime.resampling.resample_with_context",
    ),
    CapabilitySpec(
        id="multi_view_projection",
        status="stable",
        requires_agent_validation=False,
        summary="CR-05 read-only evidence & catalog projections (time, dimension, temporal_ranges, spatial, common_root, endpoints, combined).",
        limits="Zero image cost; bounded by already computed catalog/routes.",
        entry="evidenweft_runtime.views.build_evidence_views",
    ),
    CapabilitySpec(
        id="amr_scope_refinement",
        status="stable",
        requires_agent_validation=False,
        summary="Time/space/nested scope refinement records preserving source PTS bounds and zero auto-attachments.",
        limits="Provides measurement scope and candidate addresses; image delivery remains explicit.",
        entry="evidenweft_runtime.dacf_amr.refine_amr_scope",
    ),
)

EXPERIMENTAL_CAPABILITIES: tuple[CapabilitySpec, ...] = (
    CapabilitySpec(
        id="dacf_gap_advisor",
        status="experimental",
        requires_agent_validation=True,
        summary="DACF cumulative-MAD blind gap planner proposing high-change uninspected intervals and ROI bounds.",
        limits="May be attracted to salient distractors and miss ultra-short transients; advisory only, not mandatory.",
        entry="evidenweft_runtime.dacf_amr.plan_dacf_gap",
    ),
    CapabilitySpec(
        id="dynamic_weight_ranking",
        status="experimental",
        requires_agent_validation=True,
        summary="CR-06/CR-07 disjoint-root dynamic attribute weight statistics and three-valued Strong Kleene composition.",
        limits="Measured weights never rewrite theoretical binary support; n=0 remains None; not proven to beat direct selection across real tasks.",
        entry="evidenweft_runtime.weights.compute_attribute_weight",
    ),
    CapabilitySpec(
        id="separated_reference_mix",
        status="experimental",
        requires_agent_validation=True,
        summary="CR-07 separated before/after D2-false reference frame selection around detected change centers.",
        limits="Evaluated on deterministic synthetic VFR fixtures; pending live Agent understanding validation.",
        entry="evidenweft_runtime.weights.sample_references",
    ),
)

CAPABILITY_REGISTRY: dict[str, CapabilitySpec] = {
    spec.id: spec for spec in (*STABLE_CAPABILITIES, *EXPERIMENTAL_CAPABILITIES)
}


def list_capabilities(*, status: str | None = None) -> list[dict]:
    """Return registered runtime capabilities optionally filtered by 'stable' or 'experimental'."""
    items = CAPABILITY_REGISTRY.values()
    if status is not None:
        if status not in ("stable", "experimental"):
            raise ValueError(f"status must be 'stable' or 'experimental', got {status!r}")
        items = [spec for spec in items if spec.status == status]
    return [spec.to_dict() for spec in items]
