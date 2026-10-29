"""Generate report PNG figures and CSV tables from saved results only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from experiments.plot_outputs import PlotOutputs

ROOT = Path(__file__).resolve().parents[2]


def generate_plots(results_root, output=None):
    RESULTS = Path(results_root).resolve()
    outputs = PlotOutputs(output or RESULTS / "visualizations")
    # 1. inventory
    outputs.section('01_inventory')

    import hashlib, json
    import numpy as np, pandas as pd
    import matplotlib.pyplot as plt
    meta = json.loads((RESULTS / 'metadata.json').read_text(encoding='utf-8'))
    complete = json.loads((RESULTS / 'complete.json').read_text(encoding='utf-8'))
    runs = pd.read_csv(RESULTS / 'part2_runs.csv')
    edges = pd.read_csv(RESULTS / 'part2_edges.csv')
    features = pd.read_csv(RESULTS / 'part2_features.csv')
    latency_path = RESULTS / 'part2_latency.csv'
    latency = pd.read_csv(latency_path) if latency_path.exists() else pd.DataFrame()
    snapshot = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in RESULTS.glob('*.csv')}
    assert len(runs) == complete['run_records'] and len(edges) == complete['edge_records']
    primary = meta['primary_configs']
    auxiliary = meta['auxiliary_configs']
    names = {'sift/bf_crosscheck': 'SIFT CC', 'orb/bf_crosscheck': 'ORB CC', 'fast_freak/bf_crosscheck': 'FAST+FREAK CC', 'superpoint_lightglue/lightglue': 'SP+LG', 'superpoint_superglue/superglue': 'SP+SG', 'sift/bf_ratio': 'SIFT R', 'orb/bf_ratio': 'ORB R', 'fast_freak/bf_ratio': 'FAST+FREAK R', 'superpoint/bf_crosscheck': 'SP CC'}

    def label(config):
        return names.get(config, config)
    palette = dict(zip(primary + auxiliary, plt.get_cmap('tab10')(np.linspace(0, 1, len(primary + auxiliary)))))
    plt.rcParams.update({'figure.dpi': 110, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11})

    def values(frame):
        return frame.dropna()

    def show_frame(frame, title, columns):
        (fig, axes) = plt.subplots(1, len(columns), figsize=(5 * len(columns), 4), squeeze=False)
        for (ax, column) in zip(axes.flat, columns):
            d = frame.groupby('config')[columns].mean().reindex(primary)
            ax.barh(np.arange(len(d)), d[column], color=[palette[c] for c in d.index])
            ax.set_yticks(np.arange(len(d)), [label(c) for c in d.index])
            ax.set_title(column)
            ax.grid(axis='x', alpha=0.15)
        fig.suptitle(title)
        fig.tight_layout()
        outputs.save_figures()
        plt.close(fig)
    outputs.table(runs.groupby(['is_primary', 'dataset', 'image_count']).agg(records=('config', 'size'), panorama_successes=('panorama_success', 'sum')).reset_index())
    outputs.table(pd.DataFrame([{'protocol': meta['protocol'], 'python': meta['python'], 'opencv': meta['opencv'], 'gpu': meta.get('gpu'), 'cuda': meta.get('cuda'), 'primary_configs': len(primary), 'auxiliary_configs': len(auxiliary)}]))

    # 2. ground_truth
    outputs.section('02_ground_truth')

    gt = edges[edges.has_ground_truth & edges.is_primary & edges.ransac_threshold_px.eq(3)]
    if len(gt):
        metrics = ['pmr', 'precision', 'matching_score', 'recall', 'n_features', 'n_putative', 'n_correct', 'n_correspondences', 'homography_error_px', 'accuracy_5px', 'ransac_inliers', 'ransac_reprojection_error_px']
        summary = gt.groupby('config')[metrics].mean().reset_index()
        outputs.table(summary)
        d = summary.set_index('config').reindex(primary)
        (fig, axes) = plt.subplots(1, 2, figsize=(13, 5))
        m = d[['pmr', 'precision', 'matching_score', 'recall']].to_numpy() * 100
        im = axes[0].imshow(m, aspect='auto', vmin=0, vmax=100, cmap='YlGnBu')
        axes[0].set_xticks(range(4), ['PMR', 'Precision', 'Score', 'Recall'])
        axes[0].set_yticks(range(len(d)), [label(c) for c in d.index])
        axes[0].set_title('GRAF matching (%)')
        for i in range(len(d)):
            for j in range(4):
                axes[0].text(j, i, f'{m[i, j]:.1f}', ha='center', va='center', color='white' if m[i, j] > 60 else 'black')
        fig.colorbar(im, ax=axes[0], fraction=0.04)
        axes[1].barh(range(len(d)), d.homography_error_px, color=[palette[c] for c in d.index])
        axes[1].set_yticks(range(len(d)), [label(c) for c in d.index])
        axes[1].set_xlabel('Mean finite GT corner error (px)')
        axes[1].set_title('GT geometry; failures remain separate')
        fig.tight_layout()
        outputs.save_figures()
        plt.close(fig)
        outputs.table(gt[['config', 'source_image', 'target_image', 'n_features', 'n_putative', 'n_correct', 'n_correspondences', 'homography_success', 'homography_error_px']])

    # 3. ransac_thresholds
    outputs.section('03_ransac_thresholds')

    d = edges[edges.is_primary & edges.has_ground_truth]
    if len(d):
        grouped = d.groupby(['config', 'ransac_threshold_px'])[['accuracy_5px', 'ransac_inliers', 'homography_error_px', 'ransac_reprojection_error_px']].mean()
        (fig, axes) = plt.subplots(1, 4, figsize=(19, 4))
        for (ax, metric) in zip(axes, ['accuracy_5px', 'ransac_inliers', 'homography_error_px', 'ransac_reprojection_error_px']):
            for config in primary:
                part = grouped.loc[config]
                factor = 100 if metric == 'accuracy_5px' else 1
                ax.plot(part.index, part[metric] * factor, 'o-', label=label(config), color=palette[config])
            ax.set(xlabel='RANSAC threshold (px)', title=metric)
            ax.grid(alpha=0.2)
        axes[-1].legend(fontsize=8)
        fig.tight_layout()
        outputs.save_figures()
        plt.close(fig)
        outputs.table(grouped.reset_index())

    # 4. panoramas
    outputs.section('04_panoramas')

    scene_defaults = {s['id']: s['references'][0] for s in meta['scenes']}
    baseline = runs[runs.is_primary & runs.ransac_threshold_px.eq(3) & runs.blend.eq('average')].copy()
    baseline = baseline[baseline.apply(lambda r: r.reference == scene_defaults[r.scene], axis=1)]
    for scene in meta['scenes']:
        d = baseline[baseline.scene.eq(scene['id'])]
        if not len(d):
            continue
        (fig, axes) = plt.subplots(len(primary), 1, figsize=(14, 3.6 * len(primary)), squeeze=False)
        for (ax, config) in zip(axes.flat, primary):
            row = d[d.config.eq(config)]
            if len(row) and row.iloc[0].panorama_success:
                r = row.iloc[0]
                ax.imshow(plt.imread(RESULTS / r.panorama_file))
                ax.set_title(label(config) + f' | {int(r.canvas_width)} x {int(r.canvas_height)}')
            else:
                ax.text(0.05, 0.5, label(config) + ' | failure: ' + (str(row.iloc[0].failure_reason) if len(row) else 'not measured'), transform=ax.transAxes)
            ax.axis('off')
        fig.tight_layout()
        outputs.save_figures()
        plt.close(fig)

    # 5. common_roi
    outputs.section('05_common_roi')

    for scene in [s for s in meta['scenes'] if len(s['images']) >= 3]:
        d = baseline[baseline.scene.eq(scene['id'])]
        if not len(d):
            continue
        (fig, axes) = plt.subplots(1, len(primary), figsize=(4 * len(primary), 4), squeeze=False)
        for (ax, config) in zip(axes.flat, primary):
            row = d[d.config.eq(config)]
            if len(row) and row.iloc[0].panorama_success:
                ax.imshow(plt.imread(RESULTS / row.iloc[0].crop_file))
            else:
                ax.text(0.1, 0.5, 'failure')
            ax.set_title(label(config))
            ax.axis('off')
        fig.suptitle(scene['id'] + ' | identical original-image ROI')
        fig.tight_layout()
        outputs.save_figures()
        plt.close(fig)

    # 6. reference_image
    outputs.section('06_reference_image')

    triples = runs[runs.is_primary & runs.image_count.ge(3) & runs.ransac_threshold_px.eq(3) & runs.blend.eq('average')]
    outputs.table(triples[['config', 'scene', 'reference', 'panorama_success', 'canvas_width', 'canvas_height', 'canvas_efficiency', 'overlap_rgb_mae', 'independent_edge_residual_px', 'independent_edge_valid_count']])
    for scene in triples.scene.unique():
        refs = sorted(triples[triples.scene.eq(scene)].reference.unique())
        (fig, axes) = plt.subplots(len(primary), len(refs), figsize=(8 * len(refs), 3.5 * len(primary)), squeeze=False)
        for (row_axes, config) in zip(axes, primary):
            for (ax, ref) in zip(row_axes, refs):
                row = triples[triples.scene.eq(scene) & triples.config.eq(config) & triples.reference.eq(ref)]
                if len(row) and row.iloc[0].panorama_success:
                    ax.imshow(plt.imread(RESULTS / row.iloc[0].panorama_file))
                else:
                    ax.text(0.1, 0.5, 'failure')
                ax.set_title(label(config) + f' | reference index {ref}')
                ax.axis('off')
        fig.tight_layout()
        outputs.save_figures()
        plt.close(fig)

    # 7. independent_edges
    outputs.section('07_independent_edges')

    independent = triples[triples.reference.eq(triples.reference.max())]
    if len(independent):
        show_frame(independent, 'Independent unused-edge diagnostic (not GT)', ['independent_edge_residual_px'])
        outputs.table(independent[['config', 'scene', 'independent_edge_available', 'independent_edge_valid_count', 'independent_edge_residual_px', 'manual_point_count', 'manual_error_px']])
    failures = runs[~runs.panorama_success]
    if len(failures):
        outputs.table(failures[['config', 'scene', 'reference', 'ransac_threshold_px', 'blend', 'homography_success', 'failure_reason']])

    # 8. threshold_roi
    outputs.section('08_threshold_roi')

    for scene in [s for s in meta['scenes'] if len(s['images']) >= 3]:
        thresholds = meta['options']['thresholds']
        ref = scene['references'][0]
        (fig, axes) = plt.subplots(len(primary), len(thresholds), figsize=(5 * len(thresholds), 3 * len(primary)), squeeze=False)
        for (row_axes, config) in zip(axes, primary):
            for (ax, t) in zip(row_axes, thresholds):
                d = runs[runs.scene.eq(scene['id']) & runs.config.eq(config) & runs.reference.eq(ref) & runs.ransac_threshold_px.eq(t) & runs.blend.eq('average')]
                if len(d) and d.iloc[0].panorama_success:
                    ax.imshow(plt.imread(RESULTS / d.iloc[0].crop_file))
                else:
                    ax.text(0.1, 0.5, 'failure')
                ax.set_title(label(config) + f' | {t:g}px')
                ax.axis('off')
        fig.suptitle(scene['id'] + ' | same original-image ROI')
        fig.tight_layout()
        outputs.save_figures()
        plt.close(fig)

    # 9. blending
    outputs.section('09_blending')

    keys = ['scene', 'config', 'reference', 'ransac_threshold_px']
    a = runs[runs.blend.eq('average')]
    f = runs[runs.blend.eq('feather')]
    if len(a) and len(f):
        blends = a.merge(f, on=keys, suffixes=('_average', '_feather'), validate='one_to_one')
        b = blends[blends.is_primary_average & blends.ransac_threshold_px.eq(3)]
        outputs.table(b[keys + ['blend_boundary_rgb_jump_average', 'blend_boundary_rgb_jump_feather', 'overlap_rgb_mae_average', 'overlap_rgb_mae_feather']])
        if len(triples):
            scene = triples.scene.iloc[0]
            ref = scene_defaults[scene]
            (fig, axes) = plt.subplots(len(primary), 2, figsize=(11, 3.5 * len(primary)), squeeze=False)
            for (row_axes, config) in zip(axes, primary):
                for (ax, blend) in zip(row_axes, ['average', 'feather']):
                    d = runs[runs.scene.eq(scene) & runs.config.eq(config) & runs.reference.eq(ref) & runs.ransac_threshold_px.eq(3) & runs.blend.eq(blend)]
                    if len(d) and d.iloc[0].panorama_success:
                        ax.imshow(plt.imread(RESULTS / d.iloc[0].crop_file))
                    else:
                        ax.text(0.1, 0.5, 'failure')
                    ax.set_title(label(config) + ' | ' + blend)
                    ax.axis('off')
            fig.tight_layout()
            outputs.save_figures()
            plt.close(fig)

    # 10. runtime
    outputs.section('10_runtime')

    if len(latency):
        outputs.table(latency[['config', 'scene', 'image_count', 'success', 'first_request_ms', 'warm_e2e_ms', 'warm_e2e_std_ms', 'matcher_setup_ms', 'shared_extractor_setup_ms', 'device', 'failure_reason']])
        d = latency[latency.image_count.ge(3)]
        if len(d):
            show_frame(d, 'Measured uncached complete request; initialized models', ['first_request_ms', 'warm_e2e_ms'])
    d = baseline[baseline.image_count.ge(3)]
    if len(d):
        show_frame(d, 'Different timing boundaries — do not confuse', ['estimated_uncached_stages_ms', 'cached_request_wall_ms'])
        outputs.table(d[['config', 'scene', 'extraction_ms', 'matching_ms', 'ransac_ms', 'composition_ms', 'canvas_ms', 'warp_ms', 'blend_ms']])

    # 11. memory
    outputs.section('11_memory')

    costs = runs[runs.is_primary].groupby('config')[['gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes', 'descriptor_payload_bytes']].max().reset_index()
    for col in ['gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes', 'descriptor_payload_bytes']:
        costs[col.replace('_bytes', '_MiB')] = costs[col] / 2 ** 20
    outputs.table(costs.drop(columns=['gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes', 'descriptor_payload_bytes']))
    outputs.table(features.groupby('feature_source').agg(unique_extractions=('extraction_id', 'nunique'), mean_features=('features_image1_total', 'mean'), bytes_per_descriptor=('bytes_per_descriptor', 'first')).reset_index())

    # 12. matcher_controls
    outputs.section('12_matcher_controls')

    controls = pd.read_csv(RESULTS / 'shared_feature_validation.csv')
    assert controls.shared_features_and_extraction.all()
    outputs.table(controls)
    control_pairs = [('sift/bf_ratio', 'sift/bf_crosscheck'), ('orb/bf_ratio', 'orb/bf_crosscheck'), ('fast_freak/bf_ratio', 'fast_freak/bf_crosscheck'), ('superpoint/bf_crosscheck', 'superpoint_lightglue/lightglue'), ('superpoint_lightglue/lightglue', 'superpoint_superglue/superglue')]
    pairs = []
    base = edges[edges.ransac_threshold_px.eq(3) & ~edges.diagnostic_only]
    for (first, second) in control_pairs:
        left = base[base.config.eq(first)]
        right = base[base.config.eq(second)]
        joined = left.merge(right, on=['source_image', 'target_image'], suffixes=('_first', '_second'), validate='one_to_one')
        if not len(joined):
            continue
        for field in ['feature_sha256_image1', 'feature_sha256_image2', 'extraction_id_image1', 'extraction_id_image2']:
            assert joined[field + '_first'].equals(joined[field + '_second'])
        for metric in ['matching_ms', 'ransac_inliers', 'ransac_reprojection_error_px', 'homography_error_px', 'n_correct', 'matching_score', 'accuracy_5px']:
            valid = joined[metric + '_first'].notna() & joined[metric + '_second'].notna()
            delta = joined.loc[valid, metric + '_second'] - joined.loc[valid, metric + '_first']
            pairs.append({'first': label(first), 'second': label(second), 'metric': metric, 'paired_valid_edges': int(valid.sum()), 'mean_delta_second_minus_first': delta.mean() if len(delta) else np.nan})
    outputs.table(pd.DataFrame(pairs))

    # 13. match_examples
    outputs.section('13_match_examples')

    d = edges[edges.is_primary & edges.ransac_threshold_px.eq(3) & edges.has_ground_truth]
    if len(d):
        target = d.target_image.iloc[-1]
        (fig, axes) = plt.subplots(len(primary), 3, figsize=(19, 3.5 * len(primary)), squeeze=False)
        for (row_axes, config) in zip(axes, primary):
            selected = d[d.config.eq(config) & d.target_image.eq(target)]
            for (ax, kind) in zip(row_axes, ['correct', 'incorrect', 'inliers']):
                if len(selected):
                    path = RESULTS / selected.iloc[0].matches_directory / (kind + '.png')
                    if path.exists():
                        ax.imshow(plt.imread(path))
                ax.set_title(label(config) + ' | ' + kind)
                ax.axis('off')
        fig.tight_layout()
        outputs.save_figures()
        plt.close(fig)

    # 14. conclusions
    outputs.section('14_conclusions')

    conclusions = []
    if len(gt):
        means = gt.groupby('config').homography_error_px.mean().dropna()
        if len(means):
            c = means.idxmin()
            conclusions.append({'问题': 'GRAF 3px baseline：有限 GT corner error', '观测': f'{label(c)} 最低：{means[c]:.3f}px', '边界': '仅两个 pairs；失败和 GT accuracy 同看'})
    d = triples[(triples.reference == triples.reference.max()) & triples.panorama_success] if len(triples) else triples
    if len(d) and d.independent_edge_residual_px.notna().any():
        row = d.loc[d.independent_edge_residual_px.idxmin()]
        conclusions.append({'问题': '三图独立边一致性', '观测': f'{label(row.config)} 当前最低：{row.independent_edge_residual_px:.3f}px', '边界': '独立边内点依赖方法，不是 GT'})
    if len(latency):
        d = latency[latency.image_count.ge(3) & latency.success]
        if len(d):
            row = d.loc[d.warm_e2e_ms.idxmin()]
            conclusions.append({'问题': '三图实际完整请求时间', '观测': f'{label(row.config)} 当前最低：{row.warm_e2e_ms:.2f}ms', '边界': '记录硬件/初始化模型；单场景，不等于通用实时保证'})
    if len(a) and len(f):
        valid = blends.panorama_success_average & blends.panorama_success_feather
        delta = blends.loc[valid, 'blend_boundary_rgb_jump_feather'] - blends.loc[valid, 'blend_boundary_rgb_jump_average']
        conclusions.append({'问题': '同 H/mask 的 feathering 过渡', '观测': f'{int(delta.lt(0).sum())}/{len(delta)} 配对的边界跳变下降', '边界': '重复阈值/参考不是独立样本；不证明几何改善'})
    outputs.table(pd.DataFrame(conclusions))

    # 15. input_integrity
    outputs.section('15_input_integrity')

    assert all((hashlib.sha256(path.read_bytes()).hexdigest() == sha for (path, sha) in snapshot.items()))
    return outputs.finish()
