# 统计表与指标定义

所有CSV是保存的Part1数据统计；脚本未运行图像计算。空单元格=NaN，非零假值。

| 表/前缀 | 单位与分组 |
| --- | --- |
| CONFIGURATION_RANKING | 17 primary组合，各一行；overall N580/I285/V295 |
| hpatches_metrics | 17 primary+2compatible controls × 3 scopes=57行；overall116/I57/V59 sequence clusters |
| synthetic_level_metrics | 19组合×40settings=760行，每行8sources；identity是唯一保存测量，仅参考 |
| synthetic_endpoint_metrics | 19组合×9types=171行；每行16pairs/8sources，保持物理类型独立 |
| synthetic_source_endpoint_means | 每source每type端点均值，保留两level的依赖，19×9×8=1368行 |
| bf_paired_differences | 7 BF方法×3 scopes×16指标=336行，delta=CC−Ratio |
| learned_matcher_controls | SP六配对+RootSIFT三配对，9×3×16=432行，delta=second−first |
| pipeline_paired_differences | 136 primary配对×3 scopes×16指标=6528行，不自动表示matcher-only |
| synthetic_paired_endpoint_differences | 7 BF+9control配对×9types×16指标=2304行，source cluster |
| graf_metrics | 17 primary+2controls=19行，各2pairs/1cluster，无CI |
| official_summary_reconciliation | 612项数值检查，原comparison值与本目录值 |
| confidence_interval_reconciliation | 608个原category cluster CI边界值与本目录值一致 |
| unique_extraction_measurements | dataset内按extraction_id去重；reused_row_sides指CSV复用次数，非独立replicates |
| selection_decisions / BF_STRATEGY_RECOMMENDATIONS | 明示判断与角色，不是新增计算指标 |

`*_mean/median/std/valid_count`是各自有效pair行的均值/中位数/样本std/N；原ratio metric作行均值。`pair_count`始终全部行。`failure_count`为homography_success=False行，`invalid_error_count`含所有未定义error；accuracy≥0≤1，百分比呈现×100。`accuracy_3px/5px`=success且有限corner transfer error≤threshold；失败不计accuracy成功但不填error。`correct_lt4/10/50`为该pair n_correct不足阈值比例，仅诊断。

`homography_error_p90/p95/p99/p100_px`是有限corner errors的分位数/max；`error_top1pct_count`=ceil(.01*Nvalid)，`error_top1pct_sum_share`为这些最大errors之和/全部有限errors和；`error_mean_without_max_diagnostic_px`仅尾部影响诊断，不改写rank或官方指标。

`extraction_pair_ms`为两图四个classic stage之和（必须四项齐全），否则为两项joint extraction之和（必须两项齐全）；`pair_stage_total_ms`=extraction pair+matching，必须两者有效。`descriptor_pair_bytes`=两图descriptor数组bytes之和；MiB=bytes/2^20；`descriptor_dim`为数组第二维，二值descriptor以bytes为维度，不能把32字节误说成32bit。

CI为2000/seed0 cluster percentile95%；overall HP分层保持I/V。leave-one-cluster-out剔除整source/sequence，估计仍为有效行均值。paired `first_marginal_mean/second_marginal_mean`各自有效；`first_paired_mean/second_paired_mean`共同有效；`delta_second_minus_first_mean`只用后者减前者。win/tie/less counts以原始指标数值大小定义：对error/time，second_greater并不表示更好。success/accuracy使用全pair分母。

`*_rank`=1最好、tie min；升序（低优）：overall_failure_rate、pair_stage_total_ms、descriptor_pair_bytes；降序（高优）：accuracy、n_correct、endpoint rotation/scale accuracy。不存在总排名/加权score。`pareto_view_accuracy_cost`最大V5px最小V阶段；`pareto_all_cpu_view_accuracy_cost`同目标且extractor/matcher都CPU（GPU组合留NaN表示不适用）；`pareto_geometry_reliability_cost`另加overall低failure、V高correct、rotation/scale高accuracy。flag true表示点估计非支配，非统计胜出；dominated_by列表按同目标点估计。

端点参数：rotation±90、scale.5/2、translationX/Y±.25W/H、shear±.25、perspective±.12、brightness±60、contrast.6/1.4、gamma.6/1.6。每类两端仍同source依赖；类型间禁止把参数数值当共同severity或求无权重总体鲁棒性分。
