# Stage 16 / CR-02 reproduction

This research starts at EvidenWeft CR-01 commit fb94fb0047e40420102c82f4ed447027de5c3df6. The runner imports M3 descriptor matching and the affine verifier from VisuReach v0.6.0, pinned at 2f17ed1264834245d5c634ecf30baaf47f4996d4. The legacy CR-01 runner exports the pinned historical EvidenWeft sources at 5574ccdae650d66c6c9a3977960c28120fcae67d. The actual AMR harness is from VisuReach 53b0310372c3533941e9179b130f5ef70584f4f4.

```bash
# Run from the EvidenWeft checkout, with the VisuReach checkout alongside it.
git -C ../dsh-visureach fetch origin refs/tags/v0.6.0:refs/tags/v0.6.0 refs/heads/research/bwi-01
python3.12 -m venv ../cr02-venv
../cr02-venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
export CR02_PYTHON="$(cd ../cr02-venv/bin && pwd)/python"
bash research/cloud-cr02/reproduce.sh "$(realpath -m ../cr02-output)" ../dsh-visureach one
```

Use FFmpeg/FFprobe with x264 and x264rgb. Node 24 runs the real engineering AMR harness. The single-video `one` plan exercises legacy R0/M0, 5 FPS and full release D1–D6, five R1–R4 schedules, the independent review and nomination serialization. Other plans are `smoke`, `development`, `holdout` and `all`. The full run regenerates sources and acquires all requested baseline receipts when no previous outputs exist. Optional `CR02_CR01_CACHE` supplies read-only old fixture bytes. For holdout, check the versioned lock before rendering. Preserve the result and exposure record when reviewing individual holdout scenes.

`OUT/data` contains source video, evaluation-only rubric and frozen CR-01 runtime. `OUT/runs` holds actual source-PTS measurements, point correspondences, relation records, model validation and signed receipts. `OUT/review` opens rubric and source independently. All measured comparisons in a profile are unique PTS pairs, even when reused by several sampling schedules. Repeating a command reuses a verified prediction checkpoint. Changed source, code or artifacts require a fresh checkpoint. Use only one runner for a given output profile and case. The shell wrapper uses a workspace lock.

For targeted runs, invoke `runner.py OUT --suite NAME --profile near|scale`, then `review.py OUT --suite NAME --profile ...` and `evidence.py OUT --suite NAME --profile ...`. Each accepts the absolute output root. The compact export, per-comparison ledger, image witnesses and proofs are in [results](results/README.md). The verdict definitions and limitations are in the [Stage 16 report](STAGE16_REPORT.md).
