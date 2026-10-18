# 报告统计与图表程序

这些程序读取已有结果。报告图由普通 Python/Matplotlib 生成，输出 PNG 和 CSV。

| 程序 | 用途 | 默认输出 |
| --- | --- | --- |
| `plot_part1_results.py` | Part 1 的检测、匹配、几何、变换、耗时、内存、FAST/BRIEF 和定性图表 | `results/part1-17x40-v1/visualizations/` |
| `plot_part2_results.py` | Part 2 的几何、阈值、panorama、crop、参考、融合、耗时与显存图表 | 输入结果目录的 `visualizations/` |
| `analyze_part1_results.py` | 从完整 17×40 协议 raw CSV 重算分组统计、cluster bootstrap、配对比较及五张概览图 | `results/part1-17x40-v1/analysis/` |
| `analyze_part2_case_study.py` | 从已保存特征、边和拼接矩阵分析额外 c→a 边冲突，输出诊断表与匹配图 | `results/part2-v1/comparison/` |

在项目根目录使用：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B tools/plot_part1_results.py
.\.venv\Scripts\python.exe -X utf8 -B tools/plot_part2_results.py
.\.venv\Scripts\python.exe -X utf8 -B tools/plot_part2_results.py --results-root results/part2-my-photos-v1
```

画图程序的 `figures/` 保存 PNG，`tables/` 保存完整精度 CSV，按主题编号。已有非空输出拒绝覆盖；可用 `--output` 指定全新目录。画图代码只读取 CSV/JSON/已有 PNG。

Part 1 默认使用 `docs/part2_selection/` 的既有统计表。仅在需要重算统计时执行 `analyze_part1_results.py`，之后向画图程序传 `--analysis-root results/part1-17x40-v1/analysis`。该统计程序仅支持完整正式库存，不用于任意 3–5 序列的子集。

Part 2 图表的实现在 `src/experiments/plot_part2.py`，也由实验完成后的汇总入口调用；验证与 comparison 汇总表保留在 `src/experiments/report_part2.py`。

`analyze_part2_case_study.py` 不重新提取特征、匹配或估计 H；它会根据已保存的 H 对图像做 warp 来检查重叠。该脚本绑定正式 `part2-v1`，已有产物时拒绝覆盖，目前可以直接阅读已有结果。
