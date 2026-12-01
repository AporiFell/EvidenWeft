# CR-02 experiment outputs

- summary.json contains source and environment provenance, cohorts, arms, open verdicts, held-out model comparisons, and checked engineering outputs.
- per-video.csv records each measured video, scale and arm, including source SHA-256, review counts and compute costs.
- comparisons.json.gz records every reviewed comparison's native PTS, supported point totals, structure counts and separate arm verdict counts. The common calculation identity is source hash plus endpoints. The R2 view uses the same underlying R1 records. Three pairs of inherited case IDs share identical encoded source hashes. The summary lists these aliases and retains the original published per-case denominators.
- reference-errors.json.gz compares the original phase translation and new validated estimate on the same measured hull. Both are compared with the independent synthetic background projection.
- nomination-usage.json.gz records baseline and augmented natural-catalogue coverage, proof counts, and directory and Figure 1/2 contracts.
- witnesses contains uncropped synthetic native PNGs, independent verdicts and an additional labeled overlay for comparison. Video and caches can be regenerated from the frozen fixture specifications and are kept outside Git.

CR-01 cohorts are exposed for CR-02. The source/rubric lock and experimental code were committed before the new holdout render. The versioned amendment converts a NumPy boolean to JSON while preserving the original decision and prediction. Holdout witnesses were picked following scoring.

Git provenance for the two prerequisite deliveries is a823c5643ffc70d42985ef27bec2fa596df89209 for the frozen candidate and ab955a06327d0f745adc912a3b8ff47330e8445c for the reviewed serialization and reproducibility tools. Both branch heads were independently checked against the HTTPS remote before the results commit.
