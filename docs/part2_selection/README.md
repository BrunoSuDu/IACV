# Part 1 → Part 2 的选型依据

本目录保留已完成 Part 1 结果的统计 CSV、概览图、指标定义和配置选择说明，也是 `tools/plot_part1_results.py` 的默认统计输入。

- `PART1_TO_PART2_SELECTION.md`：选型论证与证据。
- `PART2_RECOMMENDED_CONFIGS.md`：实验前确定的主配置与规格。
- `METRIC_DEFINITIONS.md`：指标、分母和统计口径。
- CSV、PNG 与 `analysis_provenance.json`：结论使用的数值、图表与输入身份。

这些文档描述预选时的状态；Part 2 的实际结果见 `results/part2-v1/comparison/PART2_RESULTS.md`。

重算统计的程序已整理为 `tools/analyze_part1_results.py`，默认写到新的 `results/part1-17x40-v1/analysis/`。绘图程序支持 `--analysis-root` 读取新统计，现有统计不覆盖。具体命令见项目 README。
