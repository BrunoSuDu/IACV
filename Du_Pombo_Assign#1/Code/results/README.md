# Submitted experimental results

The numerical records are complete and unchanged. PNGs are a representative
selection to avoid distributing several gigabytes of repeated visual output.
All failures and all tested parameter settings remain in the CSVs.

| Run | Main scope | Numerical panorama records |
| --- | --- | ---: |
| part1-17x40-v1 | 17 configurations plus controls; HPatches, GRAF, synthetic; FAST/BRIEF | Not applicable |
| part2-v1 | GRAF and Keble | 432 |
| part2-my-photos-v2 | Main phone illustration: junction | 144 |
| part2-my-photos-v3 | Additional phone case: street | 144 |
| part2-my-photos-v4 | Additional phone case: shelf | 144 |

Part 1 contains 9860 HPatches, 5440 synthetic and 34 GRAF primary rows,
1804 auxiliary rows, plus separate 84-row FAST and 24-row BRIEF studies.
Use `docs/part2_selection/` and Part 1's `comparison/` for complete summaries.

Part 2 `part2_runs.csv`, `part2_edges.csv`, `part2_features.csv` and
`part2_latency.csv` provide panorama, correspondence, feature and timing records.
`metadata.json`, `complete.json`, `model_manifests/`, feature arrays and edge
arrays preserve experimental provenance. GRAF is the only Part 2 dataset with
GT. A successful image output does not establish geometric correctness.

Each run's `included_panoramas.csv` lists the full panoramas physically provided:
all five main configurations at 3 px with average blending and the default
reference, plus first-reference and central-feather SIFT examples for triples. Selected
common-region crops also show all tested thresholds and the main paired blending
comparison. Precomputed overview PNGs are in `visualizations/figures/`; all
exported numeric plotting tables remain in `visualizations/tables/`.

Historical CSVs also name output files intentionally omitted from this compact
submission. Their absence is not an experimental failure and must not change
the numerical denominators. Reproduce a complete run to regenerate every image.
The full-image Part 2 validator expects a complete rerun; use
`python tools/verify_submission.py` to check this curated submission instead.

Original absolute paths are preserved in raw records for provenance; the
reproduction commands use the included inputs and relative paths. Old phone v1,
virtual environments, pretrained weights, HPatches images, temporary documents,
browser profiles and old report/appendix drafts are intentionally excluded.
