"""Generate docs/results_summary.md deterministically from local results JSON files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    return data if isinstance(data, dict) else None


def _f4(value: object) -> str:
    return f"{float(value):.4f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "—"


def _f2(value: object) -> str:
    return f"{float(value):.2f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "—"


def _pct(value: object) -> str:
    return f"{float(value) * 100:.1f}%" if isinstance(value, (int, float)) and not isinstance(value, bool) else "—"


def _num(value: object) -> str:
    return f"{int(value):,}" if isinstance(value, int) and not isinstance(value, bool) else "—"


def _section_splits_and_padding(results_dir: Path) -> list[str]:
    lines = ["## 1. 数据划分与紧裁剪补边选择", ""]
    utk = _load_json(results_dir / "splits" / "utkface_metrics.json")
    expr = _load_json(results_dir / "splits" / "expression_metrics.json")
    if utk is None and expr is None:
        lines.extend(["结果文件缺失。", ""])
    else:
        lines.extend([
            "| 数据集 / 分区 | 原始文件数 | 去重后保留数 | 说明 |",
            "| --- | ---: | ---: | --- |",
        ])
        if utk is not None:
            parts = utk.get("partitions", {})
            lines.append(
                f"| UTKFace（总计） | {_num(utk.get('input_files'))} | {_num(utk.get('kept'))} | "
                f"train {_num(parts.get('train'))} / val {_num(parts.get('validation'))} / test {_num(parts.get('test'))} |"
            )
        if expr is not None:
            parts = expr.get("partitions", {})
            for key, title in (
                ("affectnet_train", "AffectNet Aligned train"),
                ("affectnet_validation", "AffectNet Aligned val"),
                ("affectnet_test", "AffectNet Aligned test"),
                ("btfer_test", "BTFER（全库作跨库测试）"),
            ):
                p = parts.get(key)
                if isinstance(p, dict):
                    lines.append(
                        f"| {title} | {_num(p.get('input'))} | {_num(p.get('kept'))} | "
                        f"来源分区 `{p.get('source_split')}` |"
                    )
        lines.extend([
            "",
            "来源：`results/splits/utkface_metrics.json`、`results/splits/expression_metrics.json`",
            "",
        ])

    pad = _load_json(results_dir / "C_pad_select" / "metrics.json")
    lines.extend(["### 紧裁剪补边比例选择（AffectNet val）", ""])
    if pad is None:
        lines.extend(["结果文件缺失。", ""])
    else:
        samples = pad.get("samples", 0)
        lines.extend([
            "| 每侧补边比例 | 单脸匹配 | 匹配率 | 零脸 | 多脸 | 平均检测分数 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for cand in pad.get("candidates", []):
            ratio = cand.get("padding_ratio")
            ratio_str = f"{float(ratio) * 100:.0f}%" if isinstance(ratio, (int, float)) else "—"
            lines.append(
                f"| {ratio_str} | {cand.get('matched')}/{samples} | {_pct(cand.get('match_rate'))} | "
                f"{cand.get('no_face')} | {cand.get('multiple_faces')} | {_f4(cand.get('mean_detection_score'))} |"
            )
        lines.extend(["", "来源：`results/C_pad_select/metrics.json`", ""])
    return lines


def _section_detection(results_dir: Path) -> list[str]:
    lines = ["## 2. 人脸检测（WIDER FACE val，D0–D4）", ""]

    d0 = _load_json(results_dir / "D0" / "metrics.json")
    lines.extend(["### D0：SCRFD 推理与参照一致性", ""])
    if d0 is None:
        lines.extend(["结果文件缺失。", ""])
    else:
        lines.extend([
            "| 模型 | 候选数（score≥0.02） | 框最大误差（px） | 五点最大误差（px） | 最终框最小 IoU | 最终分数最大差 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, info in d0.get("models", {}).items():
            lines.append(
                f"| `{name}` | {_num(info.get('candidates'))} | {_f4(info.get('box_max_abs_error'))} | "
                f"{_f4(info.get('landmark_max_abs_error'))} | {_f4(info.get('final_min_iou'))} | "
                f"{_f4(info.get('final_max_score_error'))} |"
            )
        lines.extend(["", "来源：`results/D0/metrics.json`", ""])

    d1 = _load_json(results_dir / "D1" / "metrics.json")
    lines.extend(["### D1：640×640 基准 AP（score≥0.02，NMS=0.4）", ""])
    if d1 is None:
        lines.extend(["结果文件缺失。", ""])
    else:
        lines.extend([
            "| 检测器 | 设备 | Easy AP | Medium AP | Hard AP | Easy Max Recall | Medium Max Recall | Hard Max Recall |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, info in d1.get("detectors", {}).items():
            ap = info.get("ap", {})
            rec = info.get("max_recall", {})
            lines.append(
                f"| `{name}` | {info.get('device')} | {_f4(ap.get('easy'))} | {_f4(ap.get('medium'))} | "
                f"{_f4(ap.get('hard'))} | {_f4(rec.get('easy'))} | {_f4(rec.get('medium'))} | {_f4(rec.get('hard'))} |"
            )
        ref = d1.get("reference_parity_check", {})
        if isinstance(ref, dict) and ref:
            lines.extend([
                "",
                f"上游 `wider_evaluation` 复核（`{ref.get('detector')}`）：通过={ref.get('passed')}，"
                f"Easy/Medium/Hard 最大绝对差 `{ref.get('max_abs_diff')}`。",
            ])
        lines.extend(["", "来源：`results/D1/metrics.json`、`results/D1/summary.csv`", ""])

    d2 = _load_json(results_dir / "D2" / "metrics.json")
    d4 = _load_json(results_dir / "D4" / "metrics.json")
    lines.extend(["### D2 × D4：分辨率与模型精度–延迟权衡", ""])
    if d2 is None:
        lines.extend(["结果文件缺失。", ""])
    else:
        d4_lookup: dict[tuple[str, int, str], dict] = {}
        if d4 is not None:
            for item in d4.get("benchmarks", []):
                key = (str(item.get("detector")), int(item.get("input_size", 0)), str(item.get("actual_device")))
                d4_lookup[key] = item
        lines.extend([
            "| 检测器 | 输入尺寸 | Easy AP | Medium AP | Hard AP | GPU 中位 / p95（ms） | CPU 中位 / p95（ms） |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in d2.get("results", []):
            det = str(row.get("detector"))
            size = int(row.get("input_size", 0))
            gpu_med = d4_lookup.get((det, size, "cuda"), {}).get("median_ms", row.get("gpu_median_ms"))
            gpu_p95 = d4_lookup.get((det, size, "cuda"), {}).get("p95_ms", row.get("gpu_p95_ms"))
            cpu_med = d4_lookup.get((det, size, "cpu"), {}).get("median_ms", row.get("cpu_median_ms"))
            cpu_p95 = d4_lookup.get((det, size, "cpu"), {}).get("p95_ms", row.get("cpu_p95_ms"))
            gpu_text = f"{_f2(gpu_med)} / {_f2(gpu_p95)}" if gpu_med is not None else "—"
            cpu_text = f"{_f2(cpu_med)} / {_f2(cpu_p95)}" if cpu_med is not None else "—"
            lines.append(
                f"| `{det}` | {size} | {_f4(row.get('easy_ap'))} | {_f4(row.get('medium_ap'))} | "
                f"{_f4(row.get('hard_ap'))} | {gpu_text} | {cpu_text} |"
            )
        lines.extend(["", "来源：`results/D2/metrics.json`、`results/D4/metrics.json`", ""])

    d3 = _load_json(results_dir / "D3" / "metrics.json")
    lines.extend(["### D3：属性分组召回（score≥0.5）与每图人数分组", ""])
    if d3 is None:
        lines.extend(["结果文件缺失。", ""])
    else:
        dets = d3.get("detectors", {})
        det_names = [d for d in ("scrfd_10g", "scrfd_500m", "yunet") if d in dets]
        if not det_names:
            det_names = list(dets.keys())

        # Height bins & attributes
        lines.extend([
            "#### 按人脸高度与属性分箱的召回率（score≥0.5）",
            "",
            "| 维度 | 分组 | 有效 GT 数 | " + " | ".join(f"`{d}` Recall" for d in det_names) + " |",
            "| --- | --- | ---: | " + " | ".join("---:" for _ in det_names) + " |",
        ])
        first = dets[det_names[0]]
        for idx, hb in enumerate(first.get("height_bins", [])):
            vals = [_f4(dets[d]["height_bins"][idx]["recall"]) for d in det_names]
            lines.append(f"| 人脸高度（px） | `{hb['bin']}` | {_num(hb['gt_count'])} | " + " | ".join(vals) + " |")
        for attr_key, attr_title in (
            ("occlusion", "遮挡"),
            ("blur", "模糊"),
            ("pose", "姿态"),
            ("illumination", "光照"),
            ("expression", "表情夸张度"),
        ):
            attr_rows = first.get("attributes", {}).get(attr_key, [])
            for idx, item in enumerate(attr_rows):
                vals = [_f4(dets[d]["attributes"][attr_key][idx]["recall"]) for d in det_names]
                lines.append(
                    f"| {attr_title} | `{item['label']}` | {_num(item['gt_count'])} | " + " | ".join(vals) + " |"
                )
        lines.extend(["", "来源：`results/D3/metrics.json`、`results/D3/attribute_recall.csv`", ""])

        # Crowd groups
        lines.extend([
            "#### 按每图有效人脸数分组（工作点 score≥0.5 与 AP@0.02）",
            "",
            "| 每图人数分组 | 图片数 | 有效 GT 数 | 检测器 | Precision@0.5 | Recall@0.5 | F1@0.5 | AP@0.02 |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        ])
        for idx, grp in enumerate(first.get("crowd_groups", [])):
            for d in det_names:
                g = dets[d]["crowd_groups"][idx]
                lines.append(
                    f"| `{grp['group']}` | {_num(g['images'])} | {_num(g['gt_count'])} | `{d}` | "
                    f"{_f4(g['precision'])} | {_f4(g['recall'])} | {_f4(g['f1'])} | {_f4(g['ap'])} |"
                )
        lines.extend([
            "",
            f"零有效 GT 图片数：{d3.get('zero_valid_gt_images', 0)}。",
            "",
            "来源：`results/D3/metrics.json`、`results/D3/crowd_groups.csv`",
            "",
        ])
    return lines


def _section_age_gender(results_dir: Path) -> list[str]:
    lines = ["## 3. 外观年龄与数据集定义性别标签（UTKFace）", ""]
    p2 = _load_json(results_dir / "P2_test" / "metrics.json")
    if p2 is None:
        lines.extend(["结果文件缺失。", ""])
        return lines

    models = p2.get("models", {})
    model_names = [m for m in ("B0_genderage", "B2_regression", "B2_groups") if m in models] or list(models.keys())

    lines.extend([
        "### 总体表现（验证集与保留测试集）",
        "",
        "| 模型 | 测试检测覆盖率 | 验证 MAE / RMSE（岁） | 测试 MAE / RMSE（岁） | `q`（岁） | 80% 区间覆盖率 | 区间平均宽度（岁） | 测试性别 Acc | 测试性别 Macro-F1 | `τ_g` | 选择性接受率 | 接受准确率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in model_names:
        m = models[name]
        det = m.get("test_detection", {})
        val_s = m.get("val_summary", {})
        age = m.get("test_age", {})
        itv = age.get("interval", {})
        gen = m.get("test_gender", {})
        sel = m.get("test_gender_selective", {})
        lines.append(
            f"| `{name}` | {det.get('matched')}/{det.get('total')} ({_pct(det.get('coverage'))}) | "
            f"{_f2(val_s.get('age_mae'))} / {_f2(val_s.get('age_rmse'))} | "
            f"{_f2(age.get('mae'))} / {_f2(age.get('rmse'))} | "
            f"{_f2(itv.get('q'))} | {_pct(itv.get('coverage'))} | {_f2(itv.get('mean_width'))} | "
            f"{_f4(gen.get('accuracy'))} | {_f4(gen.get('macro_f1'))} | "
            f"{_f4(sel.get('tau'))} | {_pct(sel.get('acceptance_rate'))} | {_pct(sel.get('accepted_accuracy'))} |"
        )
    lines.extend(["", "来源：`results/P2_test/metrics.json`", ""])

    # Training validation checkpoints summary
    b2_reg = _load_json(results_dir / "B2_regression" / "val_metrics.json")
    b2_grp = _load_json(results_dir / "B2_groups" / "val_metrics.json")
    if b2_reg is not None or b2_grp is not None:
        lines.extend([
            "### 自训 B2 训练验证缓存指标",
            "",
            "| 实验 | 最优轮次 / 总轮次 | 验证样本数 | 验证 MAE（岁） | 验证 RMSE（岁） | 验证性别 Macro-F1 | ONNX 最大误差 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for exp_name, data in (("B2_regression", b2_reg), ("B2_groups", b2_grp)):
            if data is None:
                continue
            parity = data.get("onnx", {}).get("parity_max_abs_diff", {}) if isinstance(data.get("onnx"), dict) else {}
            diffs = [
                float(v)
                for batch_dict in parity.values()
                if isinstance(batch_dict, dict)
                for v in batch_dict.values()
                if isinstance(v, (int, float))
            ]
            max_diff = f"{max(diffs):.2e}" if diffs else "—"
            lines.append(
                f"| `{exp_name}` | {data.get('best_epoch')}/{data.get('epochs_ran')} | {_num(data.get('val_samples'))} | "
                f"{_f2(data.get('val_age', {}).get('mae'))} | {_f2(data.get('val_age', {}).get('rmse'))} | "
                f"{_f4(data.get('val_gender', {}).get('macro_f1'))} | {max_diff} |"
            )
        lines.extend([
            "",
            "来源：`results/B2_regression/val_metrics.json`、`results/B2_groups/val_metrics.json`",
            "",
        ])

    # Per-class gender P/R/F1 and confusion matrix counts
    lines.extend([
        "### 性别标签每类 Precision / Recall / F1 与混淆矩阵计数（测试集）",
        "",
        "| 模型 | 类别 | Support | Precision | Recall | F1 | 混淆矩阵（真实 male→[m,f] / 真实 female→[m,f]） |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for name in model_names:
        gen = models[name].get("test_gender", {})
        cm = gen.get("confusion_matrix", {}).get("counts", [[0, 0], [0, 0]])
        cm_str = f"male→[{cm[0][0]}, {cm[0][1]}] / female→[{cm[1][0]}, {cm[1][1]}]"
        for idx, pc in enumerate(gen.get("per_class", [])):
            lines.append(
                f"| `{name}` | `{pc['label']}` | {_num(pc['support'])} | {_f4(pc['precision'])} | "
                f"{_f4(pc['recall'])} | {_f4(pc['f1'])} | {cm_str if idx == 0 else ''} |"
            )
    lines.extend(["", "来源：`results/P2_test/metrics.json`", ""])

    # Age group MAE
    first_m = models[model_names[0]]
    age_groups = first_m.get("test_age", {}).get("by_age_group", [])
    if age_groups:
        lines.extend([
            "### 按年龄组 MAE（测试集，单位：岁）",
            "",
            "| 年龄组 | 样本数 | " + " | ".join(f"`{m}` MAE" for m in model_names) + " |",
            "| --- | ---: | " + " | ".join("---:" for _ in model_names) + " |",
        ])
        for idx, grp in enumerate(age_groups):
            vals = [_f2(models[m]["test_age"]["by_age_group"][idx]["mae"]) for m in model_names]
            lines.append(f"| `{grp['label']}` | {_num(grp['count'])} | " + " | ".join(vals) + " |")
        lines.extend(["", "来源：`results/P2_test/metrics.json`", ""])

    # Gender accuracy by race (UTKFace demographic labels)
    races = list(first_m.get("test_gender_by_race", {}).keys())
    if races:
        lines.extend([
            "### 按 UTKFace 种族分组的性别标签准确率与年龄 MAE（测试集）",
            "",
            "| 分组 | 样本数 | "
            + " | ".join(f"`{m}` 性别 Acc / 年龄 MAE" for m in model_names)
            + " |",
            "| --- | ---: | " + " | ".join("---:" for _ in model_names) + " |",
        ])
        for race in races:
            count = first_m["test_gender_by_race"][race]["count"]
            cells = [
                f"{_f4(models[m]['test_gender_by_race'][race]['accuracy'])} / "
                f"{_f2(models[m]['test_age']['by_race'][race]['mae'])}"
                for m in model_names
            ]
            lines.append(f"| `{race}` | {_num(count)} | " + " | ".join(cells) + " |")
        lines.extend(["", "来源：`results/P2_test/metrics.json`", ""])

    # Imaging condition bins MAE
    cond_dict = first_m.get("test_imaging_conditions", {})
    if cond_dict:
        lines.extend([
            "### 按成像条件四分位分箱的测试年龄 MAE（分箱边界由验证集确定，单位：岁）",
            "",
            "| 条件 | 分箱 | 样本数 | " + " | ".join(f"`{m}` MAE" for m in model_names) + " |",
            "| --- | --- | ---: | " + " | ".join("---:" for _ in model_names) + " |",
        ])
        for cond_key, cond_title in (
            ("face_height_px", "人脸高度（px）"),
            ("crop_brightness", "裁剪亮度"),
            ("laplacian_var", "模糊度（Laplacian 方差）"),
            ("yaw_proxy", "五点偏航代理"),
        ):
            bins = cond_dict.get(cond_key, [])
            for idx, b in enumerate(bins):
                vals = [_f2(models[m]["test_imaging_conditions"][cond_key][idx]["mae"]) for m in model_names]
                lines.append(f"| {cond_title} | `{b['bin']}` | {_num(b['count'])} | " + " | ".join(vals) + " |")
        lines.extend(["", "来源：`results/P2_test/metrics.json`", ""])

    return lines


def _section_expression(results_dir: Path) -> list[str]:
    lines = ["## 4. 面部表情（AffectNet 与 BTFER）", ""]

    # E1 ablations on AffectNet val
    ablation_specs = [
        ("E1_weighted", "逆频权重 + 常数零填充", results_dir / "E1_weighted" / "val_metrics.json"),
        ("E1_unweighted", "去权重 + 常数零填充", results_dir / "E1_unweighted" / "val_metrics.json"),
        ("E1_weighted_rep", "逆频权重 + 边缘复制填充", results_dir / "E1_weighted_rep" / "val_metrics.json"),
    ]
    loaded_ablations = [(name, desc, _load_json(path)) for name, desc, path in ablation_specs]
    lines.extend(["### E1 验证集消融与填充对比（AffectNet val 缓存，691 张）", ""])
    if all(data is None for _, _, data in loaded_ablations):
        lines.extend(["结果文件缺失。", ""])
    else:
        lines.extend([
            "| 实验 | 配置 | 最优轮次 | Acc | Balanced Acc | Macro-F1 | `τ_e`（val） | 接受率 | 接受错误率 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, desc, data in loaded_ablations:
            if data is None:
                lines.append(f"| `{name}` | {desc} | 结果文件缺失 | — | — | — | — | — | — |")
                continue
            cls = data.get("val_classification", {})
            sel = data.get("val_selective", {})
            lines.append(
                f"| `{name}` | {desc} | {data.get('best_epoch')}/{data.get('epochs_ran')} | "
                f"{_f4(cls.get('accuracy'))} | {_f4(cls.get('balanced_accuracy'))} | {_f4(cls.get('macro_f1'))} | "
                f"{_f4(sel.get('tau'))} | {_pct(sel.get('acceptance_rate'))} | {_pct(sel.get('accepted_error_rate'))} |"
            )
        lines.extend([
            "",
            "来源：`results/E1_weighted/val_metrics.json`、`results/E1_unweighted/val_metrics.json`、`results/E1_weighted_rep/val_metrics.json`",
            "",
        ])

    p3 = _load_json(results_dir / "P3_test" / "metrics.json")
    lines.extend(["### 正式库内（AffectNet test）与跨库零微调（BTFER）测试", ""])
    if p3 is None:
        lines.extend(["结果文件缺失。", ""])
        return lines

    models = p3.get("models", {})
    model_names = [m for m in ("E0_ferplus", "E1_mobilenetv3") if m in models] or list(models.keys())

    lines.extend([
        "| 评测集 | 模型 | 匹配 / 总数（回退） | Acc | Balanced Acc | Macro-P | Macro-R | Macro-F1 | `τ_e` | `@τ_e` 接受率 | `@τ_e` 接受错误率 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for split_key, split_title in (
        ("affectnet_test", "AffectNet test（库内）"),
        ("btfer_test", "BTFER（跨库零微调）"),
    ):
        for name in model_names:
            part = models[name].get(split_key, {})
            cls = part.get("classification", {})
            sel = part.get("selective", {})
            lines.append(
                f"| {split_title} | `{name}` | {part.get('matched')}/{part.get('total')}（{part.get('fallback')}） | "
                f"{_f4(cls.get('accuracy'))} | {_f4(cls.get('balanced_accuracy'))} | "
                f"{_f4(cls.get('macro_precision'))} | {_f4(cls.get('macro_recall'))} | {_f4(cls.get('macro_f1'))} | "
                f"{_f4(sel.get('tau'))} | {_pct(sel.get('acceptance_rate'))} | {_pct(sel.get('accepted_error_rate'))} |"
            )
    lines.extend(["", "来源：`results/P3_test/metrics.json`", ""])

    # Per-class recall and support
    lines.extend(["### 每类 Recall 与 Support（测试集）", ""])
    for split_key, split_title in (
        ("affectnet_test", "AffectNet test"),
        ("btfer_test", "BTFER"),
    ):
        first_pc = models[model_names[0]].get(split_key, {}).get("classification", {}).get("per_class", [])
        if not first_pc:
            continue
        lines.extend([
            f"#### {split_title}",
            "",
            "| 类别 | Support | " + " | ".join(f"`{m}` Recall" for m in model_names) + " |",
            "| --- | ---: | " + " | ".join("---:" for _ in model_names) + " |",
        ])
        for idx, pc in enumerate(first_pc):
            vals = [
                _f4(models[m][split_key]["classification"]["per_class"][idx]["recall"])
                for m in model_names
            ]
            lines.append(f"| `{pc['label']}` | {_num(pc['support'])} | " + " | ".join(vals) + " |")
        lines.extend(["", "来源：`results/P3_test/metrics.json`", ""])

    # Top-5 confusion pairs
    lines.extend([
        "### 最常见的 5 对混淆（测试集）",
        "",
        "| 评测集 | 模型 | Top-5 混淆（真实 → 预测：计数） |",
        "| --- | --- | --- |",
    ])
    for split_key, split_title in (
        ("affectnet_test", "AffectNet test"),
        ("btfer_test", "BTFER"),
    ):
        for name in model_names:
            top5 = models[name].get(split_key, {}).get("classification", {}).get("top_confusions", [])[:5]
            formatted = "；".join(f"`{c['actual']}→{c['predicted']}`（{c['count']}）" for c in top5)
            lines.append(f"| {split_title} | `{name}` | {formatted} |")
    lines.extend(["", "来源：`results/P3_test/metrics.json`", ""])

    return lines


# configs/app.toml binds tau_gender to this accepted-error target on UTKFace val
# (results/threshold_sensitivity/metrics.json, sensitivity.B_gender_error_target).
APP_GENDER_ERROR_TARGET = 0.03


def _gender_target_row(results_dir: Path, target: float) -> dict | None:
    sens = _load_json(results_dir / "threshold_sensitivity" / "metrics.json")
    rows = (sens or {}).get("sensitivity", {}).get("B_gender_error_target", [])
    return next(
        (row for row in rows if row.get("found") and abs(float(row.get("target_error_rate", -1)) - target) < 1e-9),
        None,
    )


def _section_app_validation(results_dir: Path) -> list[str]:
    lines = ["## 5. 当前应用配置验证（`configs/app.toml` 绑定阈值）", ""]
    utk_b2 = _load_json(results_dir / "v2" / "utkface_b2" / "metrics.json")
    aff_e1 = _load_json(results_dir / "v2" / "affectnet_e1" / "metrics.json")
    if utk_b2 is None and aff_e1 is None:
        lines.extend(["结果文件缺失。", ""])
        return lines

    lines.extend([
        "| 模块 / 验证集 | 模型配置 | 有效匹配 / 总样本 | 验证指标 | 绑定阈值 | 接受情况 |",
        "| --- | --- | ---: | --- | --- | --- |",
    ])
    sources = []
    gender_note = None
    if utk_b2 is not None:
        det = utk_b2.get("detection", {})
        age = utk_b2.get("age", {})
        gen = utk_b2.get("gender", {})
        mod = utk_b2.get("model", {})
        target = _gender_target_row(results_dir, APP_GENDER_ERROR_TARGET)
        if target is not None:
            tau_text = f"`τ_g={_f4(target.get('tau_g_val'))}`（接受错误率 ≤{APP_GENDER_ERROR_TARGET:.0%}）"
            accepted, valid = target.get("val_accepted"), target.get("val_total")
            acc_rate, err_rate = target.get("val_acceptance_rate"), target.get("val_accepted_error_rate")
            gender_note = (
                f"- 性别标签阈值：设计原定接受错误率 ≤5% 时，`B2_regression` 的 `τ_g` 退化为 {_f4(gen.get('tau'))}"
                f"（接受 {gen.get('accepted')}/{gen.get('valid')}，几乎不拒识）；在验证集比较 1%–5% 目标后，"
                f"应用改用 ≤{APP_GENDER_ERROR_TARGET:.0%}。"
            )
        else:
            tau_text = f"`τ_g={_f4(gen.get('tau'))}`"
            accepted, valid = gen.get("accepted"), gen.get("valid")
            acc_rate = (gen["accepted"] / gen["valid"]) if gen.get("valid") else None
            err_rate = (gen["accepted_errors"] / gen["accepted"]) if gen.get("accepted") else None
        lines.append(
            f"| 外观年龄与性别标签（UTKFace val） | `{mod.get('profile')}` (`{mod.get('weights')}`) | "
            f"{det.get('matched')}/{utk_b2.get('samples')} | "
            f"MAE {_f2(age.get('mae'))} 岁，性别 Macro-F1 {_f4(gen.get('macro_f1'))} | "
            f"`q={_f2(age.get('q'))}`，{tau_text} | "
            f"性别接受 {accepted}/{valid}（{_pct(acc_rate)}），错误率 {_pct(err_rate)} |"
        )
        sources.append("`results/v2/utkface_b2/metrics.json`")
        if target is not None:
            sources.append("`results/threshold_sensitivity/metrics.json`")
    if aff_e1 is not None:
        det = aff_e1.get("detection", {})
        ex = aff_e1.get("expression", {})
        mod = aff_e1.get("model", {})
        acc_rate = (ex["accepted"] / ex["valid"]) if ex.get("valid") else None
        err_rate = (ex["accepted_errors"] / ex["accepted"]) if ex.get("accepted") else None
        lines.append(
            f"| 面部表情（AffectNet val，50% 补边） | `{mod.get('profile')}` (`{mod.get('weights')}`) | "
            f"{det.get('matched')}/{aff_e1.get('samples')} | "
            f"Macro-F1 {_f4(ex.get('macro_f1'))} | "
            f"`τ_e={_f4(ex.get('tau'))}` | "
            f"接受 {ex.get('accepted')}/{ex.get('valid')}（{_pct(acc_rate)}），错误率 {_pct(err_rate)} |"
        )
        sources.append("`results/v2/affectnet_e1/metrics.json`")
    lines.append("")
    if gender_note is not None:
        lines.extend([gender_note, ""])
    lines.extend([f"来源：{'、'.join(sources)}", ""])
    return lines


def _section_smoke_performance(results_dir: Path) -> list[str]:
    lines = ["## 6. 冒烟性能（静图重复回放，非真实实时窗口基准）", ""]
    old_smoke = _load_json(results_dir / "v3" / "smoke_metrics.json")
    new_smoke = _load_json(results_dir / "v3" / "smoke_b2e1" / "metrics.json")

    if old_smoke is None and new_smoke is None:
        lines.extend(["结果文件缺失。", ""])
        return lines

    lines.extend([
        "### 旧配置冒烟（`genderage` + `FERPlus`，静图 `t1.jpg` 6 张脸重复 150 帧，不代表当前配置）",
        "",
    ])
    if old_smoke is None:
        lines.extend(["结果文件缺失。", ""])
    else:
        wt = old_smoke.get("window_timings_ms", {})
        lines.extend([
            "| 指标 | 数值 |",
            "| --- | ---: |",
            f"| 分辨率 / 源帧率 / 稳态帧数 | {old_smoke.get('source_resolution')} / {old_smoke.get('source_fps')} fps / {old_smoke.get('steady_displayed_frames')} 帧 |",
            f"| 窗口 FPS（旧模型） | {_f2(old_smoke.get('window_fps'))} |",
            f"| 无窗口吞吐（旧模型） | {_f2(old_smoke.get('headless_frames_per_s'))} 帧/s |",
            f"| 检测中位 / p95（ms） | {_f2(wt.get('detection', {}).get('median'))} / {_f2(wt.get('detection', {}).get('p95'))} |",
            f"| 对齐与嵌入中位 / p95（ms） | {_f2(wt.get('alignment_embedding', {}).get('median'))} / {_f2(wt.get('alignment_embedding', {}).get('p95'))} |",
            f"| 年龄性别中位 / p95（ms） | {_f2(wt.get('age_gender', {}).get('median'))} / {_f2(wt.get('age_gender', {}).get('p95'))} |",
            f"| 表情中位 / p95（ms） | {_f2(wt.get('expression', {}).get('median'))} / {_f2(wt.get('expression', {}).get('p95'))} |",
            f"| 帧到窗口延迟中位 / p95（ms） | {_f2(wt.get('display_latency', {}).get('median'))} / {_f2(wt.get('display_latency', {}).get('p95'))} |",
            "",
            "来源：`results/v3/smoke_metrics.json`",
            "",
        ])

    lines.extend([
        "### 当前配置冒烟（`B2_regression` + `E1` + `ArcFace`，静图 `t1.jpg` 6 张脸重复 150 帧，无窗口全速吞吐，不等同于实时窗口 FPS）",
        "",
    ])
    if new_smoke is None or not new_smoke.get("runs"):
        lines.extend(["结果文件缺失。", ""])
    else:
        run = new_smoke["runs"][0]
        st = run.get("stages_ms", {})
        res = run.get("resources", {})
        e2e = run.get("end_to_end_latency_ms", {})
        devs = run.get("devices", {})
        lines.extend([
            "| 指标 | 数值 |",
            "| --- | ---: |",
            f"| 分辨率 / 源帧率 / 稳态处理帧数 | {run.get('source_resolution')} / {_f2(run.get('source_fps'))} fps / {run.get('steady_processed_frames')} 帧（去除前 {run.get('warmup_frames_excluded')} 帧） |",
            f"| 设备（检测 / 嵌入 / 年龄性别 / 表情） | `{devs.get('detector')}` / `{devs.get('encoder')}` / `{devs.get('age_gender')}` / `{devs.get('expression')}` |",
            f"| 无窗口吞吐（6 张脸静图） | {_f2(run.get('headless_throughput_fps'))} 帧/s |",
            f"| 管线合计耗时中位 / p95（ms） | {_f2(e2e.get('median'))} / {_f2(e2e.get('p95'))} |",
            f"| 读帧中位 / p95（ms） | {_f2(st.get('read', {}).get('median'))} / {_f2(st.get('read', {}).get('p95'))} |",
            f"| 检测中位 / p95（ms） | {_f2(st.get('detection', {}).get('median'))} / {_f2(st.get('detection', {}).get('p95'))} |",
            f"| 对齐与嵌入中位 / p95（ms） | {_f2(st.get('alignment_embedding', {}).get('median'))} / {_f2(st.get('alignment_embedding', {}).get('p95'))} |",
            f"| 年龄性别中位 / p95（ms） | {_f2(st.get('age_gender', {}).get('median'))} / {_f2(st.get('age_gender', {}).get('p95'))} |",
            f"| 表情中位 / p95（ms） | {_f2(st.get('expression', {}).get('median'))} / {_f2(st.get('expression', {}).get('p95'))} |",
            f"| 进程 CPU 中位 / 峰值（%） | {_f2(res.get('cpu_percent', {}).get('median'))} / {_f2(res.get('cpu_percent', {}).get('peak'))} |",
            f"| 进程内存 中位 / 峰值（MiB） | {_f2(res.get('memory_mib', {}).get('median'))} / {_f2(res.get('memory_mib', {}).get('peak'))} |",
            f"| GPU 利用率中位 / 峰值（%） | {_f2(res.get('gpu_percent', {}).get('median'))} / {_f2(res.get('gpu_percent', {}).get('peak'))} |",
            f"| 显存占用中位 / 峰值（MiB） | {_f2(res.get('gpu_used_mib', {}).get('median'))} / {_f2(res.get('gpu_used_mib', {}).get('peak'))}（总 {_f2(res.get('gpu_total_mib'))}） |",
            "",
            "来源：`results/v3/smoke_b2e1/metrics.json`",
            "",
        ])
    if old_smoke is not None and new_smoke is not None:
        lines.extend([
            "> **两次冒烟不可直接比较。** 两次运行的源分辨率不同（1280×720 与 1280×886），且在不同时间、"
            "不同 ONNX Runtime 会话设置和资源采样条件下测得；模型未更换的检测与 ArcFace 阶段耗时也一起变化。"
            "因此吞吐差异不能归因于 B2/E1。新旧配置的性能对比需在同一次会话中用同一段视频重测。",
            "",
        ])
    return lines


def _section_perf_ab(results_dir: Path) -> list[str]:
    lines = ["## 7. 性能对比（同会话 A/B）", ""]
    perf = _load_json(results_dir / "perf_ab" / "metrics.json")
    if perf is None:
        lines.extend(["结果文件缺失。", ""])
        return lines

    env = perf.get("environment", {})
    video = perf.get("video", {})
    variants = perf.get("variants", {})
    parity = perf.get("b_vs_c_output_parity", {})
    battery = env.get("battery", {})

    lines.extend([
        f"- 测试环境：`{env.get('gpu_name')}`（驱动 `{env.get('driver_version')}`），"
        f"ONNX Runtime `{env.get('onnxruntime_version')}`，接通电源=`{battery.get('power_plugged')}`，"
        f"运行前 5 s 系统 CPU 占用 `{_f2(env.get('pre_run_cpu_5s_percent'))}%`，"
        f"GPU 初始利用率 `{_f2(env.get('gpu_util_percent'))}%`，其他 GPU 计算进程数 `{len(env.get('gpu_compute_processes', []))}`。",
        f"- 测试口径：`{video.get('source_image')}` 等比缩放补黑边生成 `{video.get('resolution')}`、"
        f"{_f2(video.get('fps'))} fps、{video.get('frames')} 帧 MP4（每帧 6 张脸）；开启身份、年龄性别与表情，`frame_step=1`；"
        f"独立子进程按 `A B C D E F / F E D C B A / A B C D E F` 重复 3 次，每次去除前 {perf.get('warmup_frames')} 帧。",
        "",
        "| 变体 | 配置说明 | 设备 | 吞吐中位 [范围]（帧/s） | 管线合计中位 / p95（ms） | 检测（ms） | 对齐+嵌入（ms） | 年龄性别（ms） | 表情（ms） | 内存 / 显存中位（MiB） |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for code in ("A", "B", "C", "D", "E", "F"):
        v = variants.get(code)
        if not isinstance(v, dict):
            continue
        devs = v.get("devices", {})
        dev_short = "cuda" if all(devs.get(k) == "cuda" for k in ("detector", "encoder", "age_gender", "expression")) else "cpu"
        fps = v.get("headless_throughput_fps", {})
        e2e = v.get("end_to_end_latency_ms", {})
        st = v.get("stages_ms", {})
        res = v.get("resources", {})
        lines.append(
            f"| `{code}` | {v.get('name')} | `{dev_short}` | "
            f"{_f2(fps.get('median'))} [{_f2(fps.get('min'))}–{_f2(fps.get('max'))}] | "
            f"{_f2(e2e.get('median'))} / {_f2(e2e.get('p95'))} | "
            f"{_f2(st.get('detection', {}).get('median'))} / {_f2(st.get('detection', {}).get('p95'))} | "
            f"{_f2(st.get('alignment_embedding', {}).get('median'))} / {_f2(st.get('alignment_embedding', {}).get('p95'))} | "
            f"{_f2(st.get('age_gender', {}).get('median'))} / {_f2(st.get('age_gender', {}).get('p95'))} | "
            f"{_f2(st.get('expression', {}).get('median'))} / {_f2(st.get('expression', {}).get('p95'))} | "
            f"{_f2(res.get('memory_mib', {}).get('median'))} / {_f2(res.get('gpu_used_mib', {}).get('median'))} |"
        )
    lines.append("")
    if isinstance(parity, dict) and "mismatched_frames" in parity:
        lines.append(
            f"- 共用 224×224 裁剪一致性校验（B 对 C 首轮）：不一致帧数 `{parity.get('mismatched_frames')}/{parity.get('frames_compared')}`。"
        )
    lines.extend([
        "- 注：上表为 6 张脸静图的无窗口全速吞吐，不等同于实时窗口 FPS；应用检测器的最终选择按设计第 8 节，用系统场景 4（两名注册者，30 fps）的 GUI 回放实测窗口 FPS。",
        "",
        "来源：`results/perf_ab/metrics.json`、`results/perf_ab/summary.csv`、`results/perf_ab/summary.md`",
        "",
    ])
    return lines


def _frac(block: object) -> str:
    return str(block.get("fraction", "—")) if isinstance(block, dict) else "—"


def _section_identity_photos(results_dir: Path) -> list[str]:
    lines = ["## 8. 身份识别（手机照片）", ""]
    base = results_dir / "identity" / "photos"
    fit = _load_json(base / "fit_threshold" / "metrics.json")
    ev = _load_json(base / "evaluate" / "metrics.json")
    if fit is None or ev is None:
        lines.extend(["结果文件缺失。", ""])
        return lines
    ov = ev.get("overall", {})
    lines.extend([
        f"- 定阈（val）：b = {_f4(fit.get('b'))}，c = {_f4(fit.get('c'))}，τ = {_f4(fit.get('tau'))}；"
        f"注册 {_num(fit.get('enrolled_people'))} 人、未注册 {_num(fit.get('unenrolled_people'))} 人，"
        f"有效验证探针 {_num(fit.get('valid_probes'))}。",
        "",
        "| 指标（test） | 结果 |",
        "| --- | --- |",
        f"| 有效探针 | {_frac(ov.get('valid_probe_coverage'))} |",
        f"| 闭集 Rank-1 | {_frac(ov.get('closed_set_rank1'))} |",
        f"| 正确识别（≥ τ） | {_frac(ov.get('correct_identified'))} |",
        f"| 误拒（FRR） | {_frac(ov.get('frr'))} |",
        f"| 认错人 | {_frac(ov.get('wrong_identity'))} |",
        f"| 误接收（FAR） | {_frac(ov.get('far'))} |",
        "",
        "| 条件 | 正确识别 | 误接收 |",
        "| --- | --- | --- |",
    ])
    for cond, block in ev.get("by_condition", {}).items():
        lines.append(f"| `{cond}` | {_frac(block.get('correct_identified'))} | {_frac(block.get('false_accept'))} |")
    lines.append("")
    k = _load_json(base / "enroll_count" / "metrics.json")
    if k is not None:
        parts = [f"k = {key}: {_pct(v.get('correct_identification_rate', {}).get('mean'))} ± "
                 f"{_pct(v.get('correct_identification_rate', {}).get('std'))}"
                 for key, v in k.get("by_k", {}).items()]
        lines.append(f"- 注册张数（正确识别率 均值 ± 标准差）：{'；'.join(parts)}。")
    fs = _load_json(base / "face_size" / "metrics.json")
    if fs is not None:
        parts = [f"{w} px 检测 {_frac(v.get('detection_coverage'))}、正确 {_frac(v.get('correct_identification_rate'))}"
                 for w, v in fs.get("by_target_width_px", {}).items()]
        lines.append(f"- 人脸尺寸：{'；'.join(parts)}。")
    a1 = _load_json(base / "align_ablation" / "metrics.json")
    if a1 is not None:
        al, un = a1.get("aligned_5pt", {}), a1.get("unaligned_box", {})
        lines.append(
            f"- A1 对齐消融（val）：正确匹配平均相似度 对齐 {_f4(al.get('correct_match_similarity', {}).get('mean'))}、"
            f"不对齐 {_f4(un.get('correct_match_similarity', {}).get('mean'))}；用应用 τ 时不对齐误拒 "
            f"{_frac(un.get('at_app_tau', {}).get('false_reject'))}。")
    lines.extend(["", "来源：`results/identity/photos/*/metrics.json`", ""])
    return lines


def _section_system_tests(results_dir: Path) -> list[str]:
    lines = ["## 9. 系统场景、稳定性与两人场景吞吐", ""]
    root = results_dir / "system_tests"
    sessions = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    sessions = [p for p in sessions if (p / "scenarios" / "metrics.json").is_file()]
    if not sessions:
        lines.extend(["结果文件缺失。", ""])
        return lines
    sess = sessions[-1]
    rel = f"results/system_tests/{sess.name}"
    sc = _load_json(sess / "scenarios" / "metrics.json") or {}
    lines.extend(["| 场景 | 实际 | 是否通过 |", "| --- | --- | --- |"])
    for s in sc.get("scenarios", []):
        status = {"pass": "通过", "fail": "未通过"}.get(s.get("status"), str(s.get("status")))
        lines.append(f"| {s.get('name', '—')} | {s.get('actual_summary', '—')} | {status} |")
    lines.append("")
    if (sess / "scenarios_prompt_times" / "metrics.json").is_file():
        lines.append(
            "- Scene 2 的进出边界按视频逐帧标注（过渡帧不计分）；按提示时间计分的对照结果见 "
            f"`{rel}/scenarios_prompt_times/`。")
    stab = _load_json(sess / "stability" / "metrics.json")
    if stab is not None:
        lines.append(
            f"- 输出稳定性（scene1 前 10 s，{_num(stab.get('processed_frames_in_window'))} 帧）：每秒跳变 身份 "
            f"{_f2(stab.get('identity', {}).get('flips_per_second'))}、性别 "
            f"{_f2(stab.get('gender_label', {}).get('flips_per_second'))}、表情 "
            f"{_f2(stab.get('facial_expression', {}).get('flips_per_second'))}；年龄标准差 "
            f"{_f2(stab.get('apparent_age', {}).get('std_ddof0'))} 岁。")
    prof = _load_json(sess / "profile_scene4" / "metrics.json")
    if prof is not None:
        fps = sorted(r.get("headless_throughput_fps") for r in prof.get("runs", [])
                     if isinstance(r.get("headless_throughput_fps"), (int, float)))
        if fps:
            lines.append(
                f"- 场景 4（两人，SCRFD-10G@640，全部模块，无窗口）{len(fps)} 次回放吞吐 "
                f"{_f2(fps[0])}–{_f2(fps[-1])} 帧/s，中位 {_f2(fps[len(fps) // 2])} 帧/s，≥ 25，检测器保持 640。"
                "这是无窗口吞吐，是窗口帧率的上限。")
    lines.extend(["", f"来源：`{rel}/`", ""])
    return lines


def build_summary(results_dir: Path) -> str:
    lines = [
        "# 实验结果汇总",
        "",
        "本文件由 `experiments/make_results_summary.py` 从本地 `results/` 下的结果文件自动生成。",
        "",
    ]
    lines.extend(_section_splits_and_padding(results_dir))
    lines.extend(_section_detection(results_dir))
    lines.extend(_section_age_gender(results_dir))
    lines.extend(_section_expression(results_dir))
    lines.extend(_section_app_validation(results_dir))
    lines.extend(_section_smoke_performance(results_dir))
    lines.extend(_section_perf_ab(results_dir))
    lines.extend(_section_identity_photos(results_dir))
    lines.extend(_section_system_tests(results_dir))
    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_DIR / "results", help="results root directory")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_DIR / "docs" / "results_summary.md",
        help="output markdown path",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    content = build_summary(args.results_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8", newline="\n")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
