# 辅助分析工具

正式实验使用根目录 `run_part1.py`、`run_part2.py`；这里只放从现有结果构建分析文档的工具。

| 脚本 | 输入 | 输出与用途 |
| --- | --- | --- |
| `build_part1_visual_notebook.py` | 固定分析单元与已有结果路径 | 构建 `notebooks/PART1_RESULTS_ANALYSIS.ipynb` |
| `execute_part1_visual_notebook.py` | 上述 notebook、正式 Part 1 CSV 和选型统计 | 执行只读分析并导出 HTML |
| `analyze_part2_case_study.py` | 正式 Part 2 CSV、特征与匹配数组 | 解释额外 c→a 边的冲突，保存诊断表、匹配图和结论说明 |

Part 1 的 build/execute 会改写对应 notebook/HTML，平时直接看已经执行的文件即可。Part 2 反例分析已有产物时会拒绝覆盖。以上脚本都不重新运行 detector/matcher/RANSAC 实验。

只有需要重建分析文档时，才在项目根目录使用：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B tools/build_part1_visual_notebook.py
.\.venv\Scripts\python.exe -X utf8 -B tools/execute_part1_visual_notebook.py
.\.venv\Scripts\python.exe -X utf8 -B tools/analyze_part2_case_study.py
```

最后一条与 Part 1 的两条命令相互独立。Part 2 主 notebook 的生成在 `src/experiments/report_part2.py`，由 Part 2 主入口调用。

旧的、绑定历史哈希清单的审计和选型脚本已归档到 `archive/`，不作为当前重建入口。归档脚本中的相对路径与冻结的旧清单也按原样保留。
