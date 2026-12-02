# Stage 18 development candidate

Run against the local BWI-01 vault with immutable history inputs. The archived stage14 tree must come from 5574ccdae650d66c6c9a3977960c28120fcae67d or the verified source archive. Export the VisuReach v0.6.0 plugin with the Windows line-ending policy recorded by B0. The B0 loader checks the raw tree hash.

```powershell
python -B -X utf8 research/stage18/candidate.py run --runtime <B0-plugin> --archive <stage14-source-snapshot> --vault <vault-manifest> --cases <fixed-regression-json> --prior-density <stage14-results> --output <new-output>
python -B -X utf8 research/stage18/review.py --out <new-review-folder> <one-or-more-case-output-directories>
python -B -X utf8 research/stage18/evaluate.py --stage <stage18-results> --stage13 <sealed-stage13-results> --runtime <B0-plugin> --candidates <pilot> <fixed> <recordings>
```

The comparison plan contains coarse routes at 5 and 10 FPS, adjacent actual source samples, and nearest legal earlier samples around 0.20 and 0.45 seconds. Shared pairs have one correspondence bank. Spatial residual roots and the narrower R0 point route document separate calculations on the same endpoints. The candidate consumes the exact original clock. Geometry, point-path and spatial data are measured on the unrotated 320-wide grid. Original image delivery uses native source dimensions. Evidence is supplemental to the full-source D1–D6 catalogue.

`candidate.py relations` can reuse the same signed catalogue manifest in a separate output directory. Use `--disable R0`, `R3`, `R4`, `E` or `spatial`. R4 uses the shared coherent grouping primitive even with R3 output off. E uses available R3/R4 routes individually and verifies local support on actual intermediate rasters. Base image-plane pairs do not need R0, R3, R4, E, scene detection or object identities. No U or J procedure is run. No result asserts a continuous physical trajectory, identity, contact or cause.

Each bundle signs the files consumed by the VisuReach study profile. The full comparison bank and tracked support remain local in compressed receipts. The signed route index is queryable independently of original images. Verification uses actual source SHA, native PTS and equivalent frozen catalogue outputs. The relation sidecar does not change the nomination inventory.

[Validation and limits](VALIDATION.md)
