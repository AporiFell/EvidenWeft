# CR-01 Linux reproduction

EvidenWeft CR-01 starts from the Stage 14 study in Git history. The VisuReach 0.6.0 release provides the nomination runtime; its main checkout is irrelevant to the selected code.

```bash
# From EvidenWeft. Use Python 3.12 and a writable directory outside the checkouts.
git fetch origin research/bwi-01
git -C ../dsh-visureach fetch origin refs/tags/v0.6.0:refs/tags/v0.6.0 refs/heads/research/bwi-01
python3.12 -m venv ../cr01-venv
../cr01-venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
../cr01-venv/bin/python -B research/cloud-cr01/test_fixture.py
export CR01_PYTHON="$(cd ../cr01-venv/bin && pwd)/python"
bash research/cloud-cr01/reproduce.sh "$(realpath -m ../cr01-data)" ../dsh-visureach pilot
```

FFmpeg and FFprobe 7.1.5 were used with the bundled x264 encoders. Node 24 is used only for the engineering AMR harness. Fixtures, caches, source rasters and raw predictions go to the output directory. Byte identity is reproducible in the tested encoder environment. Each run records its versions, source SHA, actual source PTS and timebase, output hashes and per-arm costs.

- For the same comparison across more scenes, run `reproduce.sh … core`. For frozen regression or independent holdout, use `frozen` or `independent`. To execute every arm on all 240 planned samples, use `all`. The fixed cohorts share fixtures but have separate results.
- To resume, repeat the same command and use the same output directory. Completed video/arm artifacts are checked against the source, recipes, versions and output hashes. Interrupted arms restart individually. Each run manifest records pending and failed tasks. D requires a completed A on the same source.
- For matched controls, run the `controls` suite after `pilot` and `core`, then use `python -B research/cloud-cr01/regression.py OUT controls`. Run `regression.py OUT dimensions` on the completed pilot for real release dimension cut-outs. Run `amr.py OUT ../dsh-visureach` after the pilot for the pinned Node engineering checks.
- For a clean analysis split, `evaluate.py select OUT --suite NAME` uses source video and prediction artifacts only. `evaluate.py score OUT --suite NAME` opens the separate rubric tree for role, ordered, geometric and oracle evaluation. The checked-in protocol lock binds the candidate, parameters, split and scoring before holdout.

The supplementary baseline-only matrix uses `reproduce.sh … screen`. The checked-in reports distinguish it from complete multiarms. For scoped geometry run `domains.py OUT` after the pilot. Export CSV and compressed results with `summarize.py OUT RESULTS`, selected unmodified original pixels with `witnesses.py OUT RESULTS/witnesses`, and plots with `plot_results.py RESULTS --suite pilot` (optional Matplotlib 3.10). View [the Stage 15 report](STAGE15_REPORT.md) for conclusions and the completion manifest.
