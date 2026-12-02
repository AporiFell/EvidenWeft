# CR-03 Linux reproduction

The research base is EvidenWeft b041c76c49bf9dfe3843d4d4313446313c270641. This directory uses the frozen CR-01 encoder, legacy R0 and release indexer, plus the CR-02 correspondence bank, R1/R3/R4 measurements, reviewer and AMR engineering bridge. VisuReach resolves to release 2f17ed1264834245d5c634ecf30baaf47f4996d4 and research AMR 53b0310372c3533941e9179b130f5ef70584f4f4. The archived EvidenWeft reference comes from 5574ccdae650d66c6c9a3977960c28120fcae67d.

```bash
# In the EvidenWeft checkout. The VisuReach checkout is alongside it.
git -C ../dsh-visureach fetch origin refs/tags/v0.6.0:refs/tags/v0.6.0 refs/heads/research/bwi-01
python3.12 -m venv ../cr03-venv
../cr03-venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
export CR03_PYTHON="$(cd ../cr03-venv/bin && pwd)/python"
bash research/cloud-cr03/reproduce.sh "$(realpath -m ../cr03-run)" ../dsh-visureach one
```

Use FFmpeg/FFprobe with libx264rgb, Node 24 for the test harness and Linux flock. Plans are `one`, `development`, `holdout` and `all`. The complete plan can regenerate every scored video, including the explicitly exposed historical panel, from Git and the declared seeds. The historical delivery reuses content-bound upstream receipts where present and replays missing A/C predictions. The clean full plan computes all required historical receipts from the installed runtimes. Use separate output roots for the subset smoke and the full development plan when keeping independent manifests.

Prediction reads signed encoded media and comparison checkpoints. The independent audit opens the native pixels and renderer rubric after prediction. The nomination routes are derived before loading the rubric. The checkpoint binds the source SHA, upstream result SHA, recipe and runtime environment. Treat artifacts as source-specific. A changed input requires a new output directory or a stale-checkpoint decision. Experiments never join across videos.

The full plan exports compact ledgers and PNGs into OUT/export. The amplitude/seed manifest and grading rules are in [protocol-lock.json](protocol-lock.json), the reports and adoption decision in [STAGE17_REPORT.md](STAGE17_REPORT.md).

For a local proof query after the one-video run, use

```bash
"$CR03_PYTHON" -B research/cloud-cr03/query.py "$(realpath ../cr03-run)" "$(realpath ../cr03-run)" cr03-join-0-episode scale --pts 450 500
```

Sources, full comparison checkpoints and caches stay in the output directory. Query metadata and original delivery are exercised by the genuine pinned Node tools through an isolated research-catalogue fixture. The released installation uses its own default index.
