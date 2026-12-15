# EvidenWeft

<img align="right" src="assets/brand/logo.svg" width="104" alt="EvidenWeft logo" />

**A source-grounded video evidence engine for autonomous observation.**

[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Archive](https://img.shields.io/badge/data-EvidenWeft%20Archive-2b7a4b)](https://github.com/AporiFell/EvidenWeft-Archive)

[中文](README.md) · [Development Rules (AGENTS)](AGENTS.md) · [Workflow](WORKFLOW.md) · [B0 Config](benchmark/B0.json) · [Tests](tests/test_algorithm_surface.py)

EvidenWeft is an offline video evidence nomination and organization algorithm suite. It investigates which frames or local regions merit re-inspection, how evidence links should be composed across frames, and how every computation traces back to exact original source images. This repository hosts the core algorithm source code; the full DeepSeek Harness plugin lives in [VisuReach](https://github.com/AporiFell/VisuReach), and sanitized experimental results, protocol locks, and historical snapshots are archived in [EvidenWeft Archive](https://github.com/AporiFell/EvidenWeft-Archive).

See the [VisuReach 0.7 and QCSF-6 algorithm map and tests](docs/QCSF6.md) for selective nomination, relations, AMR, event proposals and sampling. Cross-repository tests require an explicit plugin path.

## Why EvidenWeft?

A frame selector alone cannot establish that an event occurred or that an apparently absent event did not occur. EvidenWeft organizes candidate evidence, records why each observation is relevant, and preserves a route back to the source. It is designed for subsequent inspection rather than replacing observation with an unverified summary.

- **Input:** decoded video frames and their source identifiers.
- **Output:** evidence candidates, comparison rationale, searchable relations and intervals for further investigation.
- **Consumer:** an observation system such as [VisuReach](https://github.com/AporiFell/VisuReach), which decides when to retrieve original evidence.

## Core Capabilities

- **Independent D1–D6 Nomination**: Preserves per-dimension nomination rationales and comparison roots separately, allowing a single source frame to carry multiple independent reasons for inspection.
- **Evidence Organization & Graph Navigation**: Figure 1 / Figure 2 local measurements and discrete wave cues support catalog search, relational adjacency, and local comparison; image references bind directly to source SHA-256, `time_base`, and integer PTS.
- **DACF / AMR Research**: Proposes transitional investigation intervals after initial nomination, tracking before/after anchors, applicability bounds, unknown gaps, and local refinement levels.
- **Stage 8 Baseline & Public Surface**: Keeps reusable nomination, catalog assembly, relational feature extraction, prototype comparison, and B0 benchmark entry points on `main`, while offloading historical per-stage runners and artifacts to Archive.

## Quick Start

Requires Python 3.12+, NumPy, OpenCV, and Pillow (exact pins in [requirements.txt](requirements.txt)). Experiments that decode raw videos additionally require FFmpeg and FFprobe; the optional CLIP semantic route requires ONNX Runtime and local model assets.

```powershell
git clone https://github.com/AporiFell/EvidenWeft.git
cd EvidenWeft
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m p224_research.mcp_server --help
```

On Bash / macOS / Linux, replace `.venv\Scripts\python.exe` with `.venv/bin/python` (on Windows, if `python` points to a Microsoft Store alias, invoke `py -3`).

To serve metadata queries over an already-prepared packet (`prepared.json`) via the lightweight stdio MCP server from the repository root:

```sh
python -m p224_research.mcp_server --packet prepared.json --log calls.jsonl --wave
```

A client can send single-line JSON-RPC requests for candidate metadata within the first five seconds, then fetch native frames explicitly via `delivery_request` using the returned frame IDs or integer PTS. For an end-to-end plugin workflow starting from raw local videos, see [VisuReach Quick Start](https://github.com/AporiFell/VisuReach#在-dsh-中安装).

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"catalog_search","arguments":{"start":0,"end":5,"page_size":6}}}
```

## Recent research evidence (not a stable release claim)

[BM02 Preview 02](https://github.com/AporiFell/EvidenWeft-Archive/blob/e78cdabf09af45101ff4cc1f4b5b4337db8edf12/bm02/benchmark/BENCHMARK.md) records 63 formal observations across seven frozen tasks, four video sources and three complete products. VisuReach CP04 achieved full recorded fact coverage and semantic CZ in 21/21 runs, with zero observed tool errors in 19/21. This evaluates the integrated product, not EvidenWeft in isolation; it does not establish general accuracy or overall superiority. Real-footage coverage is limited to one short clip. See the protocol, version locks, limitations and [Pareto diagnostics](https://github.com/AporiFell/EvidenWeft-Archive/blob/e78cdabf09af45101ff4cc1f4b5b4337db8edf12/bm02/benchmark/PARETO_DIAGNOSTICS.json). The default branch and research candidates remain distinct.


**Reproducibility boundary:** BM02 non-tool elapsed times are reference-only because of network fluctuations and provider/host effects; tool wall time is separately measured but workload- and hardware-dependent. Performance metrics describe relative results under recorded conditions only. Model-side and hardware-side reproducibility, including cross-environment rankings, are not guaranteed. Algorithm-side reproducibility is supported for documented deterministic regression and fixed-request replay with matched inputs, versions, dependencies, configuration and state; this does not guarantee bitwise equivalence across environments. [Full reproducibility policy](https://github.com/AporiFell/EvidenWeft-Archive/blob/main/REPRODUCIBILITY.md).

## Architecture

```mermaid
flowchart LR
    V["Source Frames · SHA · Real PTS"] --> N["D1–D6 Independent Nomination"]
    V --> M["Local Comparison & Residual Checks"]
    N --> I["Evidence Catalog & Graph Navigation"]
    M --> I
    I --> D["DACF Transition Proposals"]
    D -. "On Demand" .-> A["AMR Local Scope Refinement"]
    V --> E["Native Original Frames"]
    A --> E
```

Nominations capture verifiable observation rationales; geometric fitting and local residuals maintain their own measurement domains and scope limits. Waveforms and transitional brackets guide navigation without preventing independent source re-reads after computation stops. Shared local structure, scene distinctions, and physical object identity each require separate evidence, with unverified spans kept explicitly unknown.

## Source layout (developer reference)

<details>
<summary>Expand detailed module map</summary>

| Path | Contents |
|---|---|
| [p1/](p1/) · [vendor/](vendor/) | Source frame readers, optical-flow / registration / photometric metrics, and baseline selector (`select_v.py`) |
| [p224_research/](p224_research/) | Lightweight stdio MCP server, selection policy, and runtime settings |
| [if09_research/](if09_research/) · [if16_research/](if16_research/) · [if17_research/](if17_research/) | Independent D1–D6 nominations, candidate merging, catalog assembly, and multi-view protocols |
| [p14_scene_prototypes/](p14_scene_prototypes/) · [p223_research/](p223_research/) | Scene prototype feature comparisons, Figure 2 temporal/spatial relation features, and delivery contracts |
| [dacf_research/](dacf_research/) · [dacf_round2/](dacf_round2/) · [dacf_round3/](dacf_round3/) | Dual-anchor field metrics, investigation brackets, and exact-PTS frame acquisition |
| [identity_first/](identity_first/) · [identity_feature_decomposition/](identity_feature_decomposition/) · [identity_catalog_matching/](identity_catalog_matching/) | Local object-feature decomposition and catalog-matching boundary helpers |
| [v05/](v05/) · [v08/](v08/) · [validation_p13_20261116/](validation_p13_20261116/) | Historical boundary partitioning, triplet-closure diagnostics, and local validation controls |
| [video_observer_offline060/](video_observer_offline060/) | Offline plugin runtime anchors and vendored `P2_24` reference; full installable bundle lives in VisuReach |
| [benchmark/](benchmark/) · [tests/](tests/) | General B0 verifier ([B0.json](benchmark/B0.json)), vault/inventory scripts, and public surface tests |
| [AGENTS.md](AGENTS.md) · [WORKFLOW.md](WORKFLOW.md) · [requirements.txt](requirements.txt) | Development rules, offline evaluation/archiving workflow, and pinned Python dependencies |

</details>

## Branches & Archive

- **`main` (default branch)**: Post-Stage-8 cleaned public algorithm surface and B0 verification tooling.
- **`research/*` branches**: Frozen stage snapshots covering Stages 9–23, BWI-01, and CR-01 through CR-07.
- **`integration/visureach-ic01`**: Unified `evidenweft_runtime` integration candidate aligned with [VisuReach](https://github.com/AporiFell/VisuReach) and [PrediLoom](https://github.com/AporiFell/PrediLoom) (kept separate from `main` pending independent audit).
- **Historical snapshots & sanitized records**: Archived source bundles, `RESEARCH_SOURCE_MANIFEST.json` SHA-256 digests, reports, and sanitized evaluations live in [EvidenWeft-Archive](https://github.com/AporiFell/EvidenWeft-Archive).

## Testing, Citation & License

- **Public surface unit tests**: From the repository root, run `python -m unittest discover -s tests -v` to verify D1–D6 nomination, catalog building, Figure 2 features, and DACF acquisition imports.
- **Raw video regression**: Follow [WORKFLOW.md](WORKFLOW.md) to run `benchmark/verify.py` and `benchmark/run.py` against local held-out selections (private source clips are not distributed in this repository).
- **Citation & license**: When citing EvidenWeft, specify the [source Release / Tag](https://github.com/AporiFell/EvidenWeft/releases) and corresponding [Archive record](https://github.com/AporiFell/EvidenWeft-Archive/blob/main/INDEX.md). Licensed under the [Apache License 2.0](LICENSE).

[Historical Research Source Snapshot (`research-source-2026-12-01`)](https://github.com/AporiFell/EvidenWeft-Archive/releases/tag/research-source-2026-12-01) · [Experiment Records (`records-2026-11-30`)](https://github.com/AporiFell/EvidenWeft-Archive/releases/tag/records-2026-11-30) · [Archive Index](https://github.com/AporiFell/EvidenWeft-Archive/blob/main/INDEX.md)

[Research branch registry](https://github.com/AporiFell/EvidenWeft-Archive/blob/main/BRANCH_REGISTRY.md) · [Brand assets](assets/brand/)
