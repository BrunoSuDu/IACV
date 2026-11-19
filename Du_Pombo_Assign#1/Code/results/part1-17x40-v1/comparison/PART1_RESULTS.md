# Part 1 measured results

Tables below are generated from completed CSV files; no predicted ranking.

95% percentile cluster bootstrap: 2000 resamples, seed 0. HPatches resamples whole sequences within illumination/viewpoint; synthetic resamples the eight fixed sources within each level. Synthetic intervals and leave-one-source-out ranges are descriptive, not population guarantees. Shared extraction IDs are counted once in unique extraction tables.

Primary HPatches records: 9860. Illumination/viewpoint are reported separately.

BF comparisons have identical feature hashes. Shared extraction measurements: 4060/4060 paired rows.

Matcher-only comparisons require identical feature hashes AND extraction IDs; separately extracted stages cannot form a strict full comparison.

Baseline SIFT versus SIFT+LightGlue changes both extraction parameters and RootSIFT normalization. Only the compatible BF control isolates the matcher.

SuperPoint BF, LightGlue and official outdoor SuperGlue share native features, scores and image dimensions; paired hashes and extraction identities are checked.

GPU and CPU timings exclude I/O, transfers, model initialization, GT evaluation, masks and RANSAC; repeated reference timings are shared measurements.

| method | matching_strategy | category | pair_count | mean_error_px | median_error_px | valid_count | failure_count | invalid_error_count | success_rate | accuracy_3px | accuracy_5px | mean_inliers | mean_reprojection_px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fast_brief | bf_crosscheck | illumination | 285 | 14.9808 | 1.0636 | 285 | 0 | 0 | 1.0000 | 0.8175 | 0.9018 | 571.4456 | 0.8310 |
| fast_brief | bf_crosscheck | viewpoint | 295 | 256.8358 | 4.7020 | 295 | 0 | 0 | 1.0000 | 0.3763 | 0.5288 | 341.5051 | 1.0801 |
| fast_brief | bf_ratio | illumination | 285 | 12.1451 | 0.9498 | 285 | 0 | 0 | 1.0000 | 0.8386 | 0.9333 | 483.9930 | 0.7453 |
| fast_brief | bf_ratio | viewpoint | 295 | 138.2164 | 4.9954 | 290 | 5 | 5 | 0.9831 | 0.3153 | 0.4915 | 245.0814 | 0.9702 |
| fast_brisk | bf_crosscheck | illumination | 285 | 26.9593 | 0.5620 | 285 | 0 | 0 | 1.0000 | 0.8456 | 0.8982 | 424.5053 | 0.5732 |
| fast_brisk | bf_crosscheck | viewpoint | 295 | 616.1830 | 4.5853 | 293 | 2 | 2 | 0.9932 | 0.3932 | 0.5186 | 242.2712 | 0.9148 |
| fast_brisk | bf_ratio | illumination | 285 | 42.0915 | 0.5911 | 285 | 0 | 0 | 1.0000 | 0.8947 | 0.9474 | 340.7263 | 0.4655 |
| fast_brisk | bf_ratio | viewpoint | 295 | 269.2630 | 4.6069 | 290 | 5 | 5 | 0.9831 | 0.3593 | 0.5017 | 159.5559 | 0.7805 |
| fast_freak | bf_crosscheck | illumination | 285 | 27.8645 | 0.5978 | 283 | 2 | 2 | 0.9930 | 0.8491 | 0.8877 | 382.8737 | 0.5856 |
| fast_freak | bf_crosscheck | viewpoint | 295 | 169.0636 | 3.5361 | 292 | 3 | 3 | 0.9898 | 0.4373 | 0.5797 | 252.4000 | 0.9256 |
| fast_freak | bf_ratio | illumination | 285 | 24.7508 | 0.6524 | 285 | 0 | 0 | 1.0000 | 0.8456 | 0.9333 | 307.1053 | 0.5069 |
| fast_freak | bf_ratio | viewpoint | 295 | 186.3612 | 4.4111 | 293 | 2 | 2 | 0.9932 | 0.3525 | 0.5390 | 168.7932 | 0.8126 |
| kaze | bf_crosscheck | illumination | 285 | 20.4500 | 1.1802 | 281 | 4 | 4 | 0.9860 | 0.7930 | 0.8877 | 381.7018 | 0.7141 |
| kaze | bf_crosscheck | viewpoint | 295 | 133.5582 | 2.8014 | 295 | 0 | 0 | 1.0000 | 0.5220 | 0.6881 | 407.4881 | 1.1543 |
| kaze | bf_ratio | illumination | 285 | 258.5594 | 1.1463 | 283 | 2 | 2 | 0.9930 | 0.7754 | 0.8632 | 318.1965 | 0.6205 |
| kaze | bf_ratio | viewpoint | 295 | 140.9828 | 3.5450 | 295 | 0 | 0 | 1.0000 | 0.4576 | 0.6305 | 321.3356 | 1.0498 |
| orb | bf_crosscheck | illumination | 285 | 935.8265 | 1.3606 | 284 | 1 | 1 | 0.9965 | 0.7193 | 0.8211 | 421.7193 | 0.8643 |
| orb | bf_crosscheck | viewpoint | 295 | 132.4025 | 3.8521 | 295 | 0 | 0 | 1.0000 | 0.4407 | 0.5661 | 409.1831 | 1.2346 |
| orb | bf_ratio | illumination | 285 | 43.3213 | 1.3698 | 284 | 1 | 1 | 0.9965 | 0.7123 | 0.8246 | 320.3719 | 0.7233 |
| orb | bf_ratio | viewpoint | 295 | 118.3265 | 4.1387 | 293 | 2 | 2 | 0.9932 | 0.3797 | 0.5559 | 286.1051 | 1.1322 |
| sift | bf_crosscheck | illumination | 285 | 34.2341 | 0.6892 | 285 | 0 | 0 | 1.0000 | 0.8421 | 0.8982 | 358.9053 | 0.5635 |
| sift | bf_crosscheck | viewpoint | 295 | 127.3891 | 1.8281 | 294 | 1 | 1 | 0.9966 | 0.6203 | 0.7627 | 447.0068 | 0.8479 |
| sift | bf_ratio | illumination | 285 | 23.5205 | 0.7018 | 285 | 0 | 0 | 1.0000 | 0.8632 | 0.9333 | 310.6772 | 0.4922 |
| sift | bf_ratio | viewpoint | 295 | 103.9005 | 2.2663 | 295 | 0 | 0 | 1.0000 | 0.5763 | 0.6847 | 389.7085 | 0.8169 |
| sift_lightglue | lightglue | illumination | 285 | 4.7671 | 0.9028 | 285 | 0 | 0 | 1.0000 | 0.8561 | 0.9474 | 645.9930 | 0.8425 |
| sift_lightglue | lightglue | viewpoint | 295 | 39.6585 | 2.0569 | 294 | 1 | 1 | 0.9966 | 0.6237 | 0.7424 | 553.7424 | 0.9814 |
| superpoint | bf_crosscheck | illumination | 285 | 1.7448 | 1.0836 | 285 | 0 | 0 | 1.0000 | 0.8842 | 0.9614 | 710.3088 | 1.1409 |
| superpoint | bf_crosscheck | viewpoint | 295 | 43.4503 | 2.5944 | 295 | 0 | 0 | 1.0000 | 0.5288 | 0.6881 | 650.1186 | 1.2533 |
| superpoint | bf_ratio | illumination | 285 | 1.6579 | 0.9407 | 285 | 0 | 0 | 1.0000 | 0.8737 | 0.9579 | 558.8281 | 1.0396 |
| superpoint | bf_ratio | viewpoint | 295 | 37.3619 | 3.1173 | 287 | 8 | 8 | 0.9729 | 0.4746 | 0.6271 | 511.4136 | 1.1684 |
| superpoint_lightglue | lightglue | illumination | 285 | 1.5430 | 1.1985 | 285 | 0 | 0 | 1.0000 | 0.8982 | 0.9789 | 881.1684 | 1.2088 |
| superpoint_lightglue | lightglue | viewpoint | 295 | 24.8120 | 2.2140 | 292 | 3 | 3 | 0.9898 | 0.6102 | 0.7695 | 826.0475 | 1.2775 |
| superpoint_superglue | superglue | illumination | 285 | 1.5748 | 1.2271 | 285 | 0 | 0 | 1.0000 | 0.8982 | 0.9754 | 898.3474 | 1.2240 |
| superpoint_superglue | superglue | viewpoint | 295 | 7.0171 | 2.0148 | 291 | 4 | 4 | 0.9864 | 0.6407 | 0.7831 | 841.9797 | 1.2908 |

Synthetic records: 5440; one identity per method/source, referenced by curves.

Synthetic and HPatches are separate benchmarks. Error bars are sample standard deviations across source images; CSV includes valid counts.

Overlap reduction and support filtering reduce the available content. The post-filter policy cannot guarantee removal of every padding influence; inspect overlap and retained counts alongside invariance curves.

GRAF has two pairs only and is supplementary qualitative/geometric evidence.

FAST/BRIEF supplementary studies cover twelve selected pairs, not full HPatches.

Homography mean, median, valid error count, failure count and success rate are separate. NaN estimates count as failures in threshold accuracy; RANSAC inliers do not imply GT-correct correspondences.
