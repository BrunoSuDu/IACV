"""Generate report PNG figures and CSV tables from saved results only."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from experiments.plot_outputs import PlotOutputs


def generate_plots(results_root=None, analysis_root=None, output=None):
    RESULTS = Path(results_root or ROOT / "results/part1-17x40-v1").resolve()
    ANALYSIS = Path(analysis_root or ROOT / "docs/part2_selection").resolve()
    outputs = PlotOutputs(output or RESULTS / "visualizations")
    # 1. inventory
    outputs.section('01_inventory')

    import hashlib, json
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    PROVENANCE = json.loads((ANALYSIS / 'analysis_provenance.json').read_text(encoding='utf-8'))

    def sha256(path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda : stream.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()
    INPUT_HASHES = {}

    def remember(path, expected=None):
        path = Path(path)
        actual = sha256(path)
        if expected is not None and actual != expected:
            raise ValueError(f'Input hash mismatch: {path}. Check that the analysis tables match the raw results.')
        INPUT_HASHES[path] = actual
    remember(ANALYSIS / 'analysis_provenance.json')
    raw_paths = sorted(RESULTS.rglob('part1_raw_results.csv'))
    assert len(raw_paths) == 14, f'Expected 14 raw CSVs, got {len(raw_paths)}'
    for path in raw_paths:
        key = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()
        assert key in PROVENANCE['raw_inputs'], key
        remember(path, PROVENANCE['raw_inputs'][key])
    raw = pd.concat([pd.read_csv(path) for path in raw_paths], ignore_index=True)
    raw['config'] = raw.method + '/' + raw.matching_strategy
    for threshold in (3, 5):
        raw[f'accuracy_{threshold}px'] = (raw.homography_success & raw.homography_error_px.le(threshold)).astype(float)
    raw['failure_rate'] = (~raw.homography_success).astype(float)
    classic_columns = [f'{stage}_ms_image{i}' for stage in ('detection', 'description') for i in (1, 2)]
    classic = raw[classic_columns].sum(axis=1, min_count=4)
    joint = raw[[f'joint_extraction_ms_image{i}' for i in (1, 2)]].sum(axis=1, min_count=2)
    raw['extraction_pair_ms'] = classic.combine_first(joint)
    raw['pair_stage_total_ms'] = raw[['extraction_pair_ms', 'matching_ms']].sum(axis=1, min_count=2)
    raw['descriptor_pair_mib'] = (raw.descriptor_memory_bytes_image1 + raw.descriptor_memory_bytes_image2) / 2 ** 20
    for i in (1, 2):
        raw[f'retained_fraction_image{i}'] = raw[f'features_image{i}_total'] / raw[f'features_before_mask_image{i}'].replace(0, np.nan)

    def read_analysis(name):
        path = ANALYSIS / name
        remember(path, PROVENANCE['analysis_artifact_sha256'][name])
        return pd.read_csv(path)
    hp_stats = read_analysis('hpatches_metrics.csv')
    syn_stats = read_analysis('synthetic_level_metrics.csv')
    endpoint_stats = read_analysis('synthetic_endpoint_metrics.csv')
    source_endpoints = read_analysis('synthetic_source_endpoint_means.csv')
    bf_pairs = read_analysis('bf_paired_differences.csv')
    learned_pairs = read_analysis('learned_matcher_controls.csv')
    pipeline_pairs = read_analysis('pipeline_paired_differences.csv')
    syn_pairs = read_analysis('synthetic_paired_endpoint_differences.csv')
    graf_stats = read_analysis('graf_metrics.csv')
    rankings = read_analysis('CONFIGURATION_RANKING.csv')
    hp = raw[raw.dataset.eq('hpatches') & raw.is_primary].copy()
    syn = raw[raw.dataset.eq('synthetic') & raw.is_primary].copy()
    graf = raw[raw.dataset.eq('graf') & raw.is_primary].copy()
    inventory = raw.groupby(['dataset', 'is_primary']).agg(records=('config', 'size'), configurations=('config', 'nunique'), pairs=('pair', 'nunique'))
    assert (len(hp), len(syn), len(graf), int((~raw.is_primary).sum())) == (9860, 5440, 34, 1804)
    assert not raw.duplicated(['dataset', 'config', 'pair']).any()
    formulas = {'pmr': ('n_putative', 'n_features'), 'precision': ('n_correct', 'n_putative'), 'matching_score': ('n_correct', 'n_features'), 'recall': ('n_correct', 'n_correspondences')}
    for (metric, (numerator, denominator)) in formulas.items():
        assert np.allclose(raw[metric], raw[numerator] / raw[denominator].replace(0, np.nan), equal_nan=True)
    assert np.isfinite(raw.select_dtypes(include='number').to_numpy()).sum() > 0
    assert not np.isinf(raw.select_dtypes(include='number').to_numpy()).any()
    outputs.table(inventory)
    metadata_path = RESULTS / 'ratio/hpatches_classical/metadata.json'
    model_metadata_path = RESULTS / 'lightglue/hpatches_superpoint/models/superpoint_lightglue.json'
    remember(metadata_path)
    remember(model_metadata_path)
    experiment_metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    model_metadata = json.loads(model_metadata_path.read_text(encoding='utf-8'))
    outputs.table(pd.DataFrame([{'Python': experiment_metadata['python'], 'OpenCV': experiment_metadata['opencv'], 'NumPy': experiment_metadata['numpy'], 'SciPy': experiment_metadata['scipy'], 'GPU': model_metadata['gpu'], 'CUDA': model_metadata['cuda'], 'device': model_metadata['device']}]))

    # 2. metrics
    outputs.section('02_metrics')

    METHOD_LABELS = {'sift': 'SIFT', 'orb': 'ORB', 'kaze': 'KAZE', 'fast_brief': 'FAST+BRIEF', 'fast_brisk': 'FAST+BRISK', 'fast_freak': 'FAST+FREAK', 'superpoint': 'SP', 'sift_lightglue': 'RootSIFT+LG', 'superpoint_lightglue': 'SP+LG', 'superpoint_superglue': 'SP+SG', 'sift_compatible_bf': 'RootSIFT control'}

    def label(config):
        (method, strategy) = config.split('/')
        suffix = {'bf_ratio': ' R', 'bf_crosscheck': ' CC'}.get(strategy, '')
        return METHOD_LABELS[method] + suffix
    ORDER = [f'{method}/bf_{strategy}' for method in ('sift', 'orb', 'kaze', 'fast_brief', 'fast_brisk', 'fast_freak', 'superpoint') for strategy in ('ratio', 'crosscheck')] + ['sift_lightglue/lightglue', 'superpoint_lightglue/lightglue', 'superpoint_superglue/superglue']
    CONTROLS = ['sift_compatible_bf/bf_ratio', 'sift_compatible_bf/bf_crosscheck']
    FOCUS = ['sift/bf_crosscheck', 'orb/bf_crosscheck', 'fast_freak/bf_crosscheck', 'superpoint/bf_crosscheck', 'superpoint_lightglue/lightglue', 'superpoint_superglue/superglue']
    TYPES = ['rotation', 'scale', 'translation_x', 'translation_y', 'shear', 'perspective', 'brightness', 'contrast', 'gamma']
    TYPE_AXIS = {'rotation': 'Angle (degrees)', 'scale': 'Scale factor', 'translation_x': 'dx / width', 'translation_y': 'dy / height', 'shear': 'Shear', 'perspective': 'Perspective strength', 'brightness': 'Brightness offset', 'contrast': 'Contrast factor', 'gamma': 'Gamma exponent'}
    PRETTY = {'accuracy_5px': 'H accuracy <=5px', 'accuracy_3px': 'H accuracy <=3px', 'homography_success': 'H estimation success', 'precision': 'Precision', 'recall': 'Recall', 'pmr': 'PMR', 'matching_score': 'Matching score', 'detector_repeatability': 'Detector repeatability', 'feature_repeatability': 'Feature repeatability', 'n_correct': 'GT-correct matches', 'n_features': 'Evaluation features', 'n_putative': 'Putative matches', 'pair_stage_total_ms': 'Extraction + matching (ms)', 'matching_ms': 'Matching (ms)', 'homography_error_px': 'Corner transfer error (px)', 'failure_rate': 'Estimation failure rate'}
    PERCENT = {'precision', 'recall', 'pmr', 'matching_score', 'accuracy_3px', 'accuracy_5px', 'homography_success', 'failure_rate', 'detector_repeatability', 'feature_repeatability', 'ransac_inlier_ratio', 'overlap_ratio', 'support_overlap_ratio', 'target_valid_ratio', 'retained_fraction_image1', 'retained_fraction_image2', 'photometric_clipped_fraction', 'photometric_saturated_fraction'}
    LOWER_BETTER = {'failure_rate', 'homography_error_px', 'matching_ms', 'pair_stage_total_ms', 'extraction_pair_ms', 'ransac_reprojection_error_px', 'descriptor_pair_bytes'}
    COLORS = dict(zip(ORDER + CONTROLS, plt.get_cmap('tab20')(np.linspace(0, 1, len(ORDER) + len(CONTROLS)))))
    plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 120, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11, 'axes.labelsize': 10, 'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 9})

    def heatmap(frame, title, ax=None, percent=False, vmin=None, vmax=None, cmap='YlGnBu', annotate=True):
        if ax is None:
            (_, ax) = plt.subplots(figsize=(max(7, 1.15 * len(frame.columns)), max(4, 0.39 * len(frame))))
        values = frame.to_numpy(dtype=float) * (100 if percent else 1)
        im = ax.imshow(np.ma.masked_invalid(values), aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(frame.columns)), frame.columns, rotation=35, ha='right')
        ax.set_yticks(range(len(frame)), [label(x) if '/' in str(x) and str(x).split('/')[0] in METHOD_LABELS else str(x) for x in frame.index])
        ax.set_title(title)
        if annotate:
            midpoint = (np.nanmax(values) + np.nanmin(values)) / 2 if np.isfinite(values).any() else 0
            for i in range(len(frame)):
                for j in range(len(frame.columns)):
                    value = values[i, j]
                    if np.isfinite(value):
                        text = f'{value:.1f}' if percent or abs(value) < 10 else f'{value:.0f}'
                        ax.text(j, i, text, ha='center', va='center', fontsize=7, color='white' if value > midpoint and cmap == 'YlGnBu' else 'black')
        plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        return ax

    def ci_rank(scope, metric, ax):
        d = hp_stats[hp_stats.is_primary & hp_stats.scope.eq(scope)].set_index('config').reindex(ORDER)
        d = d.sort_values(metric + '_mean', ascending=metric in LOWER_BETTER)
        factor = 100 if metric in PERCENT else 1
        y = np.arange(len(d))
        values = d[metric + '_mean'] * factor
        ax.scatter(values, y, c=[COLORS[x] for x in d.index], s=30, zorder=3)
        if metric + '_ci95_low' in d:
            lo = d[metric + '_ci95_low'] * factor
            hi = d[metric + '_ci95_high'] * factor
            ax.hlines(y, lo, hi, color='#586878', alpha=0.8)
        ax.set_yticks(y, [label(x) for x in d.index])
        ax.invert_yaxis()
        ax.set_title(scope)
        ax.set_xlabel(PRETTY.get(metric, metric) + (' (%)' if metric in PERCENT else ''))
        ax.grid(axis='x', alpha=0.2)

    def paired_plot(frame, scope, metrics, title, group='scope'):
        d = frame[frame[group].eq(scope)]
        (fig, axes) = plt.subplots(1, len(metrics), figsize=(5.1 * len(metrics), max(4, 0.5 * d[['first', 'second']].drop_duplicates().shape[0])))
        axes = np.atleast_1d(axes)
        for (ax, metric) in zip(axes, metrics):
            part = d[d.metric.eq(metric)].copy()
            factor = 100 if metric in PERCENT else 1
            y = np.arange(len(part))
            mean = part.delta_second_minus_first_mean * factor
            lo = part.ci95_low * factor
            hi = part.ci95_high * factor
            ax.hlines(y, lo, hi, color='#546579')
            ax.scatter(mean, y, c='#007f8b', s=25)
            ax.axvline(0, color='#bb5555', ls='--', lw=1)
            ax.set_yticks(y, [label(a) + ' → ' + label(b) for (a, b) in zip(part['first'], part['second'])])
            ax.invert_yaxis()
            ax.set_xlabel('Second − first' + (' (percentage points)' if metric in PERCENT else ''))
            ax.set_title(PRETTY.get(metric, metric))
            ax.grid(axis='x', alpha=0.15)
        fig.suptitle(title + ' | descriptive 95% paired cluster intervals', y=1.02)
        fig.tight_layout()
        outputs.save_figures()
        plt.close(fig)

    def curve_grid(metric, configs=FOCUS, show_ci=False):
        (fig, axes) = plt.subplots(3, 3, figsize=(17, 12))
        factor = 100 if metric in PERCENT else 1
        for (ax, kind) in zip(axes.flat, TYPES):
            for config in configs:
                d = syn_stats[syn_stats.config.eq(config) & syn_stats.transformation_type.eq(kind)].sort_values('transformation_strength')
                x = d.transformation_strength.to_numpy()
                y = d[metric + '_mean'].to_numpy() * factor
                ax.plot(x, y, 'o-', ms=3, lw=1.5, label=label(config), color=COLORS[config])
                if show_ci and metric + '_ci95_low' in d:
                    ax.fill_between(x, d[metric + '_ci95_low'].to_numpy() * factor, d[metric + '_ci95_high'].to_numpy() * factor, color=COLORS[config], alpha=0.08)
                baseline = syn_stats[syn_stats.config.eq(config) & syn_stats.transformation_type.eq('identity')]
                if len(baseline):
                    identity_x = 1 if kind in ('scale', 'contrast', 'gamma') else 0
                    ax.scatter([identity_x], [baseline.iloc[0][metric + '_mean'] * factor], marker='x', s=30, color=COLORS[config])
            ax.set_title(kind)
            ax.set_xlabel(TYPE_AXIS[kind])
            ax.set_ylabel(PRETTY.get(metric, metric) + (' (%)' if metric in PERCENT else ''))
            if metric in PERCENT:
                ax.set_ylim(-3, 103)
            ax.grid(alpha=0.18)
        (handles, labels) = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=min(6, len(configs)), bbox_to_anchor=(0.5, -0.01))
        fig.suptitle('Synthetic: ' + PRETTY.get(metric, metric) + ' | 8 fixed sources per level; x = shared identity reference', y=1.01)
        fig.tight_layout()
        outputs.save_figures()
        plt.close(fig)

    def primary_scope(scope):
        return hp_stats[hp_stats.is_primary & hp_stats.scope.eq(scope)].copy()

    def leaders(frame, metric, max_names=None):
        values = frame[metric + '_mean']
        best = values.min() if metric in LOWER_BETTER else values.max()
        names = [label(c) for c in frame.loc[np.isclose(values, best, atol=1e-10, rtol=1e-10), 'config']]
        if max_names and len(names) > max_names:
            return (', '.join(names[:max_names]) + f' … ({len(names)} tied)', best)
        return (', '.join(names), best)
    assert len(ORDER) == 17 and set(hp.config) == set(ORDER)

    # 3. scenario_leaders
    outputs.section('03_scenario_leaders')

    rows = []
    for scope in ('illumination', 'viewpoint', 'overall'):
        d = primary_scope(scope)
        for metric in ('accuracy_5px', 'matching_score', 'precision', 'n_correct'):
            (names, value) = leaders(d, metric)
            rows.append({'场景': scope, '目标': PRETTY.get(metric, metric), '观测最佳配置': names, '观测值': f'{100 * value:.2f}%' if metric in PERCENT else f'{value:.1f}', '证据范围': 'HPatches；点估计，比较方向看§12'})
    for kind in TYPES:
        (names, value) = leaders(endpoint_stats[endpoint_stats.is_primary & endpoint_stats.transformation_type.eq(kind)], 'accuracy_5px', 4)
        rows.append({'场景': 'Synthetic ' + kind, '目标': 'H accuracy <=5px at endpoints', '观测最佳配置': names, '观测值': f'{100 * value:.2f}%', '证据范围': '16 pairs / 8 fixed sources；完整并列见§13'})
    scenario_leaders = pd.DataFrame(rows)
    outputs.table(scenario_leaders)

    # 4. detection
    outputs.section('04_detection')

    (fig, axes) = plt.subplots(1, 2, figsize=(14, 8))
    for (ax, scope) in zip(axes, ('illumination', 'viewpoint')):
        d = primary_scope(scope).set_index('config').reindex(ORDER)
        heatmap(d[['detector_repeatability_mean', 'feature_repeatability_mean', 'pmr_mean', 'matching_score_mean']].rename(columns=lambda c: c.replace('_mean', '')), scope + ': repeatability vs matching (%)', ax, percent=True, vmin=0, vmax=100)
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    detector_columns = ['config', 'detected_keypoints_image1', 'detected_keypoints_image2', 'detected_before_limit_image1', 'features_image1_total', 'features_image2_total']
    outputs.table(hp[detector_columns].groupby('config', sort=False).mean().reindex(ORDER).reset_index())

    # 5. matching_metrics
    outputs.section('05_matching_metrics')

    (fig, axes) = plt.subplots(1, 2, figsize=(15, 8))
    for (ax, scope) in zip(axes, ('illumination', 'viewpoint')):
        d = primary_scope(scope).set_index('config').reindex(ORDER)
        heatmap(d[['pmr_mean', 'precision_mean', 'matching_score_mean', 'recall_mean']].rename(columns=lambda c: c.replace('_mean', '')), scope + ': required matching metrics (%)', ax, percent=True, vmin=0, vmax=100)
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    cols = ['config', 'scope', 'pair_count', 'n_features_mean', 'n_putative_mean', 'n_correct_mean', 'n_correspondences_mean', 'pmr_valid_count', 'precision_valid_count', 'matching_score_valid_count', 'recall_valid_count']
    outputs.table(hp_stats[hp_stats.is_primary & hp_stats.scope.isin(['illumination', 'viewpoint'])][cols])

    # 6. homography
    outputs.section('06_homography')

    (fig, axes) = plt.subplots(1, 2, figsize=(14, 8))
    for (ax, scope) in zip(axes, ('illumination', 'viewpoint')):
        ci_rank(scope, 'accuracy_5px', ax)
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    (fig, axes) = plt.subplots(1, 2, figsize=(14, 4.5))
    thresholds = np.linspace(0.25, 10, 80)
    for (ax, scope) in zip(axes, ('illumination', 'viewpoint')):
        for config in FOCUS + ['sift_lightglue/lightglue']:
            g = hp[hp.category.eq(scope) & hp.config.eq(config)]
            hit = [100 * (g.homography_success & g.homography_error_px.le(t)).mean() for t in thresholds]
            ax.plot(thresholds, hit, label=label(config), color=COLORS[config])
        for t in (3, 5):
            ax.axvline(t, color='grey', alpha=0.4, ls=':')
        ax.set(xlabel='Evaluation corner error threshold (px)', ylabel='Fraction of ALL pairs (%)', title=scope, ylim=(0, 102))
        ax.grid(alpha=0.2)
    axes[1].legend(loc='lower right')
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    v = primary_scope('viewpoint').set_index('config')
    i = primary_scope('illumination').set_index('config')
    delta = (v.accuracy_5px_mean - i.accuracy_5px_mean).sort_values() * 100

    # 7. failures_and_tails
    outputs.section('07_failures_and_tails')

    d = primary_scope('overall').set_index('config').reindex(ORDER)
    (fig, axes) = plt.subplots(1, 3, figsize=(19, 8))
    heatmap(d[['homography_success_mean', 'accuracy_3px_mean', 'accuracy_5px_mean']].rename(columns=lambda x: x.replace('_mean', '')), 'Returned H vs GT accuracy (%)', axes[0], percent=True, vmin=0, vmax=100)
    y = np.arange(len(d))
    for (metric, marker) in [('homography_error_px_mean', 'o'), ('homography_error_px_median', 's'), ('homography_error_p95_px', '^')]:
        axes[1].scatter(d[metric], y, label=metric.replace('homography_error_', ''), marker=marker, s=25)
    axes[1].set_xscale('log')
    axes[1].set_yticks(y, [label(c) for c in d.index])
    axes[1].set_title('Finite H errors: mean / median / P95')
    axes[1].set_xlabel('Corner error (px), log axis')
    axes[1].legend()
    axes[2].barh(y, d.error_top1pct_sum_share * 100, color='#cf8150')
    axes[2].set_yticks(y, [label(c) for c in d.index])
    axes[2].set_xlabel('Share of total finite error in worst 1% (%)')
    axes[2].set_title('Tail concentration')
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    outputs.table(d.reset_index()[['config', 'pair_count', 'failure_count', 'invalid_error_count', 'homography_error_px_valid_count', 'homography_error_px_mean', 'homography_error_px_median', 'homography_error_p95_px', 'homography_error_p100_px', 'error_top1pct_sum_share']])
    failure_reasons = raw[raw.is_primary & ~raw.homography_success].groupby(['dataset', 'config', 'homography_failure_reason']).size().rename('failed_pairs').reset_index()
    outputs.table(failure_reasons)
    outputs.table(hp.nlargest(10, 'homography_error_px')[['config', 'sequence', 'pair', 'homography_error_px', 'n_correct', 'ransac_inliers', 'ransac_reprojection_error_px']])
    worst = d.error_top1pct_sum_share.idxmax()

    # 8. inliers_and_residuals
    outputs.section('08_inliers_and_residuals')

    (fig, axes) = plt.subplots(1, 3, figsize=(16, 4.5))
    for (ax, config) in zip(axes, ['sift/bf_crosscheck', 'orb/bf_crosscheck', 'superpoint_lightglue/lightglue']):
        d = hp[hp.config.eq(config) & hp.category.eq('viewpoint')]
        finite = d.ransac_reprojection_error_px.gt(0) & d.homography_error_px.gt(0)
        ax.scatter(d.loc[finite, 'ransac_reprojection_error_px'], d.loc[finite, 'homography_error_px'], s=10, alpha=0.45, color=COLORS[config])
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.axhline(5, color='#aa5555', ls='--')
        ax.set(xlabel='RANSAC inlier residual (px)', ylabel='GT corner error (px)', title=label(config) + ' | viewpoint')
        ax.grid(alpha=0.15)
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    outputs.table(primary_scope('viewpoint')[['config', 'n_correct_mean', 'ransac_inliers_mean', 'ransac_inlier_ratio_mean', 'ransac_reprojection_error_px_mean', 'ransac_reprojection_error_px_valid_count', 'accuracy_5px_mean', 'failure_count']])

    # 9. sequence_difficulty
    outputs.section('09_sequence_difficulty')

    (fig, axes) = plt.subplots(2, 1, figsize=(21, 11))
    for (ax, scope) in zip(axes, ('illumination', 'viewpoint')):
        m = hp[hp.category.eq(scope)].pivot_table(index='config', columns='sequence', values='accuracy_5px', aggfunc='mean').reindex(ORDER)
        heatmap(m, scope + ': H<=5px per sequence (5 target pairs)', ax, percent=True, vmin=0, vmax=100, annotate=False)
        ax.tick_params(axis='x', labelsize=6)
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    (fig, axes) = plt.subplots(1, 2, figsize=(14, 4.5))
    for (ax, scope) in zip(axes, ('illumination', 'viewpoint')):
        for config in FOCUS:
            s = hp[hp.category.eq(scope) & hp.config.eq(config)].groupby('target_index').accuracy_5px.mean() * 100
            ax.plot(s.index, s.values, 'o-', label=label(config), color=COLORS[config])
        ax.set(title=scope, xlabel='Target image index', ylabel='H<=5px (% of ALL pairs)', xticks=[2, 3, 4, 5, 6])
        ax.grid(alpha=0.2)
    axes[1].legend()
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    hard_sequences = hp.groupby(['category', 'sequence']).agg(mean_accuracy=('accuracy_5px', 'mean'), mean_correct=('n_correct', 'mean'), failed_estimates=('failure_rate', 'sum')).sort_values('mean_accuracy')
    outputs.table(hard_sequences.head(12))

    # 10. bf_strategies
    outputs.section('10_bf_strategies')

    for scope in ('illumination', 'viewpoint'):
        paired_plot(bf_pairs, scope, ['accuracy_5px', 'precision', 'n_correct', 'matching_ms'], 'BF: ' + scope)
    outputs.table(bf_pairs[bf_pairs.scope.eq('viewpoint') & bf_pairs.metric.isin(['accuracy_5px', 'precision', 'matching_ms'])][['first', 'second', 'metric', 'delta_second_minus_first_mean', 'ci95_low', 'ci95_high', 'paired_valid_count']])
    d = bf_pairs[bf_pairs.scope.eq('viewpoint') & bf_pairs.metric.eq('accuracy_5px')]
    supported = d[d.ci95_low.gt(0)]

    # 11. learned_matcher_controls
    outputs.section('11_learned_matcher_controls')

    shared = []
    for dataset in ('hpatches', 'synthetic', 'graf'):
        for family in ('superpoint', 'sift_compatible'):
            d = raw[raw.dataset.eq(dataset) & raw.detector.eq(family)]
            fields = ['feature_sha256_image1', 'feature_sha256_image2', 'extraction_id_image1', 'extraction_id_image2']
            bad = d.groupby('pair')[fields].nunique().gt(1).any(axis=1)
            assert not bad.any()
            shared.append({'dataset': dataset, 'feature_family': family, 'pairs_checked': len(bad), 'mismatches': int(bad.sum())})
    outputs.table(pd.DataFrame(shared))
    for scope in ('illumination', 'viewpoint'):
        paired_plot(learned_pairs, scope, ['accuracy_5px', 'n_correct', 'matching_ms'], 'Controlled matchers: ' + scope)
    outputs.table(learned_pairs[learned_pairs.scope.eq('viewpoint') & learned_pairs.metric.isin(['accuracy_5px', 'recall', 'matching_ms'])][['first', 'second', 'metric', 'first_paired_mean', 'second_paired_mean', 'delta_second_minus_first_mean', 'ci95_low', 'ci95_high', 'paired_valid_count', 'matcher_only']])

    # 12. pairwise_comparisons
    outputs.section('12_pairwise_comparisons')

    (fig, axes) = plt.subplots(1, 2, figsize=(19, 8))
    for (ax, scope) in zip(axes, ('illumination', 'viewpoint')):
        values = pd.DataFrame(0.0, index=ORDER, columns=ORDER)
        support = pd.DataFrame(False, index=ORDER, columns=ORDER)
        d = pipeline_pairs[pipeline_pairs.scope.eq(scope) & pipeline_pairs.metric.eq('accuracy_5px')]
        for row in d.itertuples():
            values.loc[row.second, row.first] = 100 * row.delta_second_minus_first_mean
            values.loc[row.first, row.second] = -100 * row.delta_second_minus_first_mean
            support.loc[row.second, row.first] = row.ci95_low > 0
            support.loc[row.first, row.second] = row.ci95_high < 0
        heatmap(values, scope + ': row − column accuracy (pp)', ax, cmap='RdBu_r', vmin=-35, vmax=35, annotate=False)
        (ys, xs) = np.where(support.to_numpy())
        ax.scatter(xs, ys, s=10, c='black')
        ax.tick_params(axis='x', labelsize=7)
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)

    # 13. synthetic_endpoints
    outputs.section('13_synthetic_endpoints')

    for metric in ('accuracy_5px', 'matching_score', 'detector_repeatability'):
        d = endpoint_stats[endpoint_stats.is_primary].pivot(index='config', columns='transformation_type', values=metric + '_mean').reindex(index=ORDER, columns=TYPES)
        heatmap(d, 'Synthetic endpoints: ' + PRETTY.get(metric, metric) + ' (%)', percent=True, vmin=0, vmax=100)
        plt.tight_layout()
        outputs.save_figures()
        plt.close()
    summary = []
    for kind in TYPES:
        d = endpoint_stats[endpoint_stats.is_primary & endpoint_stats.transformation_type.eq(kind)]
        (best_score, score) = leaders(d, 'matching_score', 3)
        (best_h, acc) = leaders(d, 'accuracy_5px', 3)
        summary.append({'type': kind, 'parameters': d.endpoint_parameters.iloc[0], 'best H accuracy': best_h, 'H accuracy %': 100 * acc, 'best matching score': best_score, 'score %': 100 * score})
    outputs.table(pd.DataFrame(summary))

    # 14. synthetic_curves
    outputs.section('14_synthetic_curves')

    curve_grid('accuracy_5px')

    # 14. synthetic_curves
    outputs.section('14_synthetic_curves')

    curve_grid('matching_score')

    # 14. synthetic_curves
    outputs.section('14_synthetic_curves')

    curve_grid('precision')

    # 14. synthetic_curves
    outputs.section('14_synthetic_curves')

    curve_grid('recall')

    # 14. synthetic_curves
    outputs.section('14_synthetic_curves')

    curve_grid('detector_repeatability')

    # 14. synthetic_curves
    outputs.section('14_synthetic_curves')

    curve_grid('n_features')

    # 15. synthetic_matcher_controls
    outputs.section('15_synthetic_matcher_controls')

    configs = ['superpoint/bf_ratio', 'superpoint/bf_crosscheck', 'superpoint_lightglue/lightglue', 'superpoint_superglue/superglue']
    (fig, axes) = plt.subplots(1, 3, figsize=(16, 4.5))
    for (ax, kind) in zip(axes, ('rotation', 'scale', 'perspective')):
        for config in configs:
            d = syn_stats[syn_stats.config.eq(config) & syn_stats.transformation_type.eq(kind)].sort_values('transformation_strength')
            ax.plot(d.transformation_strength, 100 * d.accuracy_5px_mean, 'o-', label=label(config), color=COLORS[config])
        ax.set(title=kind, xlabel=TYPE_AXIS[kind], ylabel='H<=5px (%)', ylim=(-3, 103))
        ax.grid(alpha=0.2)
    axes[2].legend()
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    for kind in ('rotation', 'scale'):
        d = syn_pairs[syn_pairs.matcher_only & syn_pairs.transformation_type.eq(kind)]
        paired_plot(d, kind, ['accuracy_5px', 'n_correct'], kind + ' endpoint controls', group='transformation_type')

    # 16. transformation_asymmetry
    outputs.section('16_transformation_asymmetry')

    asym = []
    for kind in TYPES:
        d = syn_stats[syn_stats.is_primary & syn_stats.transformation_type.eq(kind)]
        (left, right) = (d.transformation_strength.min(), d.transformation_strength.max())
        a = d[d.transformation_strength.eq(left)].set_index('config')
        b = d[d.transformation_strength.eq(right)].set_index('config')
        for config in ORDER:
            asym.append({'config': config, 'type': kind, 'left': left, 'right': right, 'accuracy difference': 100 * (b.loc[config, 'accuracy_5px_mean'] - a.loc[config, 'accuracy_5px_mean']), 'score difference': 100 * (b.loc[config, 'matching_score_mean'] - a.loc[config, 'matching_score_mean'])})
    asym = pd.DataFrame(asym)
    heatmap(asym.pivot(index='config', columns='type', values='score difference').reindex(index=ORDER, columns=TYPES), 'Right endpoint − left endpoint matching score (pp)', cmap='RdBu_r', vmin=-35, vmax=35)
    plt.tight_layout()
    outputs.save_figures()
    plt.close()
    outputs.table(asym[asym.config.isin(FOCUS)][['config', 'type', 'left', 'right', 'accuracy difference', 'score difference']])

    # 17. photometric_and_overlap
    outputs.section('17_photometric_and_overlap')

    reference = 'superpoint_lightglue/lightglue'
    (fig, axes) = plt.subplots(2, 3, figsize=(16, 8))
    for (ax, kind) in zip(axes[0], ('brightness', 'contrast', 'gamma')):
        d = syn_stats[syn_stats.config.eq(reference) & syn_stats.transformation_type.eq(kind)].sort_values('transformation_strength')
        for (metric, style) in [('photometric_clipped_fraction', 'o-'), ('photometric_saturated_fraction', 's-'), ('matching_score', '^-')]:
            ax.plot(d.transformation_strength, 100 * d[metric + '_mean'], style, label=metric)
        ax.set(title=kind, xlabel=TYPE_AXIS[kind], ylabel='Pixel / feature fraction (%)')
        ax.grid(alpha=0.2)
    axes[0, 2].legend(fontsize=7)
    for (ax, kind) in zip(axes[1], ('rotation', 'scale', 'translation_x')):
        d = syn_stats[syn_stats.config.eq(reference) & syn_stats.transformation_type.eq(kind)].sort_values('transformation_strength')
        for metric in ('overlap_ratio', 'support_overlap_ratio', 'retained_fraction_image2'):
            ax.plot(d.transformation_strength, 100 * d[metric + '_mean'], 'o-', label=metric)
        ax.set(title=kind, xlabel=TYPE_AXIS[kind], ylabel='Content / retained fraction (%)')
        ax.grid(alpha=0.2)
    axes[1, 2].legend(fontsize=7)
    fig.suptitle('SP+LG: photometric and visibility context')
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    maskcols = ['config', 'transformation_type', 'transformation_strength', 'overlap_ratio_mean', 'support_overlap_ratio_mean', 'target_valid_ratio_mean', 'retained_fraction_image1_mean', 'retained_fraction_image2_mean', 'n_features_mean']
    outputs.table(syn_stats[syn_stats.config.isin(FOCUS) & syn_stats.transformation_type.eq('scale') & syn_stats.transformation_strength.isin([0.5, 2])][maskcols])

    # 18. source_sensitivity
    outputs.section('18_source_sensitivity')

    (fig, axes) = plt.subplots(1, 2, figsize=(15, 8))
    for (ax, kind) in zip(axes, ('rotation', 'scale')):
        d = endpoint_stats[endpoint_stats.is_primary & endpoint_stats.transformation_type.eq(kind)].set_index('config').reindex(ORDER)
        y = np.arange(len(d))
        ax.hlines(y, 100 * d.accuracy_5px_ci95_low, 100 * d.accuracy_5px_ci95_high, color='#65788a', lw=2, label='95% source-cluster CI')
        ax.scatter(100 * d.accuracy_5px_mean, y, c=[COLORS[c] for c in d.index], s=28)
        ax.hlines(y + 0.15, 100 * d.accuracy_5px_leave_one_cluster_out_min, 100 * d.accuracy_5px_leave_one_cluster_out_max, color='#e69a40', lw=2, label='Leave one source out')
        ax.set_yticks(y, [label(c) for c in d.index])
        ax.invert_yaxis()
        ax.set(title=kind + ' endpoints', xlabel='H<=5px (% of ALL endpoint pairs)', xlim=(-3, 103))
        ax.legend(fontsize=8)
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    (fig, axes) = plt.subplots(1, 2, figsize=(16, 8))
    for (ax, kind) in zip(axes, ('rotation', 'scale')):
        d = source_endpoints[source_endpoints.transformation_type.eq(kind) & source_endpoints.config.isin(ORDER)].copy()
        source_col = 'source_image' if 'source_image' in d else 'source'
        d[source_col] = d[source_col].map(lambda p: Path(p).parent.name)
        value_col = 'accuracy_5px_mean' if 'accuracy_5px_mean' in d else 'accuracy_5px'
        m = d.pivot(index='config', columns=source_col, values=value_col).reindex(ORDER)
        heatmap(m, kind + ': per-source endpoint accuracy (%)', ax, percent=True, vmin=0, vmax=100)
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)

    # 19. stage_costs
    outputs.section('19_stage_costs')

    d = primary_scope('overall').set_index('config').reindex(ORDER)
    stage = pd.DataFrame(index=ORDER)
    stage['Detection'] = d.detection_ms_image1_mean + d.detection_ms_image2_mean
    stage['Description'] = d.description_ms_image1_mean + d.description_ms_image2_mean
    stage['Joint extraction'] = d.joint_extraction_ms_image1_mean + d.joint_extraction_ms_image2_mean
    stage['Matching'] = d.matching_ms_mean
    (fig, axes) = plt.subplots(1, 2, figsize=(17, 8))
    left = np.zeros(len(stage))
    y = np.arange(len(stage))
    for (name, color) in zip(stage, ['#418eaa', '#91baca', '#b697c5', '#e09750']):
        values = stage[name].fillna(0).to_numpy()
        axes[0].barh(y, values, left=left, label=name, color=color)
        left += values
    axes[0].set_yticks(y, [label(c) for c in ORDER])
    axes[0].set_xlabel('Mean pair stages (ms; additive linear axis)')
    axes[0].legend()
    axes[0].set_title('Stage contributions')
    axes[1].barh(y, d.pair_stage_total_ms_mean, color=[COLORS[c] for c in ORDER])
    axes[1].set_xscale('log')
    axes[1].set_yticks(y, [label(c) for c in ORDER])
    axes[1].set_xlabel('Mean pair stages (ms; log axis)')
    axes[1].set_title('Total extraction + matching cost')
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    devices = hp[['config', 'extraction_device', 'matching_device']].drop_duplicates()
    outputs.table(stage.join(d[['pair_stage_total_ms_mean', 'matching_ms_valid_count']]).reset_index().rename(columns={'index': 'config'}).merge(devices, on='config'))
    unique_parts = []
    for i in (1, 2):
        p = hp[['extraction_id_image' + str(i), 'feature_source', 'extraction_device', f'detection_ms_image{i}', f'description_ms_image{i}', f'joint_extraction_ms_image{i}']].copy()
        p.columns = ['extraction_id', 'feature_source', 'device', 'detection_ms', 'description_ms', 'joint_extraction_ms']
        unique_parts.append(p)
    refs = pd.concat(unique_parts, ignore_index=True)
    unique = refs.drop_duplicates('extraction_id').copy()
    unique['extraction_ms'] = unique[['detection_ms', 'description_ms']].sum(axis=1, min_count=2).combine_first(unique.joint_extraction_ms)
    reuse = refs.groupby('feature_source').size().rename('referenced_row_sides').to_frame().join(unique.groupby('feature_source').size().rename('unique_extractions'))
    outputs.table(reuse)
    (fig, ax) = plt.subplots(figsize=(11, 5))
    families = sorted(unique.feature_source.unique())
    ax.boxplot([unique[unique.feature_source.eq(f)].extraction_ms.dropna().to_numpy() for f in families], tick_labels=families, showfliers=False)
    ax.set_yscale('log')
    ax.set_ylabel('Unique image extraction time (ms; log)')
    ax.set_title('Each extraction identity counted once')
    ax.tick_params(axis='x', rotation=25)
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)

    # 20. descriptor_memory
    outputs.section('20_descriptor_memory')

    schema = hp.groupby('config', sort=False).agg(descriptor_dim=('descriptor_dim', 'first'), dtype=('descriptor_dtype', 'first'), bytes_per_descriptor=('bytes_per_descriptor', 'first'), mean_pair_mib=('descriptor_pair_mib', 'mean'), p95_pair_mib=('descriptor_pair_mib', lambda x: x.quantile(0.95))).reindex(ORDER)
    schema['binary_bits'] = np.where(schema.dtype.eq('uint8'), schema.bytes_per_descriptor * 8, np.nan)
    outputs.table(schema.reset_index())
    (fig, axes) = plt.subplots(1, 2, figsize=(14, 7))
    y = np.arange(len(schema))
    for (ax, col, title) in zip(axes, ('bytes_per_descriptor', 'mean_pair_mib'), ('Bytes per descriptor', 'Mean pair descriptor payload (MiB)')):
        ax.barh(y, schema[col], color=[COLORS[c] for c in schema.index])
        ax.set_yticks(y, [label(c) for c in schema.index])
        ax.set_title(title)
        ax.grid(axis='x', alpha=0.2)
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)

    # 21. accuracy_cost_tradeoff
    outputs.section('21_accuracy_cost_tradeoff')

    def pareto_flags(d, x='pair_stage_total_ms_mean', y='accuracy_5px_mean'):
        a = d[[x, y]].to_numpy(float)
        keep = np.ones(len(a), bool)
        for j in range(len(a)):
            better = (a[:, 0] <= a[j, 0]) & (a[:, 1] >= a[j, 1]) & ((a[:, 0] < a[j, 0]) | (a[:, 1] > a[j, 1]))
            keep[j] = not better.any()
        return keep
    v = primary_scope('viewpoint').merge(devices, on='config')
    (fig, axes) = plt.subplots(1, 2, figsize=(17, 6))
    for (ax, cpu_only) in zip(axes, (False, True)):
        d = v[v.extraction_device.eq('cpu') & v.matching_device.eq('cpu')].copy() if cpu_only else v.copy()
        flags = pareto_flags(d)
        for (row, front) in zip(d.itertuples(), flags):
            ax.scatter(row.pair_stage_total_ms_mean, 100 * row.accuracy_5px_mean, s=85 if front else 23, marker='s' if row.matching_device == 'cuda' else 'o', color=COLORS[row.config], edgecolor='black' if front else 'none')
            ax.annotate(label(row.config), (row.pair_stage_total_ms_mean, 100 * row.accuracy_5px_mean), xytext=(3, 4), textcoords='offset points', fontsize=7)
        frontier = d.loc[flags].sort_values('pair_stage_total_ms_mean')
        ax.plot(frontier.pair_stage_total_ms_mean, 100 * frontier.accuracy_5px_mean, ls='--', color='grey', alpha=0.5)
        ax.set_xscale('log')
        ax.set(title='All-CPU only' if cpu_only else 'Local mixed CPU / CUDA deployment', xlabel='Pair stage time (ms; log)', ylabel='Viewpoint H<=5px (%)')
        ax.grid(alpha=0.15)
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    budget_rows = []
    for scope in ('illumination', 'viewpoint'):
        d = primary_scope(scope).merge(devices, on='config')
        for cpu_only in (False, True):
            for budget in (30, 50, 100, 250, 800, 1500):
                candidates = d[d.pair_stage_total_ms_mean.le(budget)]
                if cpu_only:
                    candidates = candidates[candidates.extraction_device.eq('cpu') & candidates.matching_device.eq('cpu')]
                if candidates.empty:
                    names = '无可行配置'
                    acc = np.nan
                else:
                    (names, acc) = leaders(candidates, 'accuracy_5px', 3)
                budget_rows.append({'scope': scope, 'deployment': 'all CPU' if cpu_only else 'local mixed', 'stage budget ms': budget, 'point-best feasible configs': names, 'H<=5px %': 100 * acc})
    outputs.table(pd.DataFrame(budget_rows))

    # 22. fast_and_brief
    outputs.section('22_fast_and_brief')

    for name in ('fast_parameters.csv', 'brief_sampling.csv'):
        remember(RESULTS / 'supplementary' / name)
    fast = pd.read_csv(RESULTS / 'supplementary/fast_parameters.csv')
    brief = pd.read_csv(RESULTS / 'supplementary/brief_sampling.csv')
    assert (len(fast), len(brief), fast.pair.nunique(), brief.pair.nunique()) == (84, 24, 12, 12)
    fast['setting'] = fast.apply(lambda r: 'SIFT' if r.method == 'sift' else f'FAST t={r.threshold:g} NMS={r.nonmax}', axis=1)
    fast_groups = fast.groupby(['dataset', 'category', 'setting'], dropna=False).agg(pairs=('pair', 'size'), keypoints=('keypoints1', 'mean'), repeatability=('repeatability', 'mean'), detection_ms=('detection_ms_image1', 'mean')).reset_index()
    outputs.table(fast_groups)
    (fig, axes) = plt.subplots(2, 3, figsize=(16, 9))
    settings = ['SIFT'] + sorted((s for s in fast.setting.unique() if s != 'SIFT'))
    for (row, scope) in zip(axes, ('illumination', 'viewpoint')):
        d = fast_groups[fast_groups.dataset.eq('hpatches') & fast_groups.category.eq(scope)].set_index('setting').reindex(settings)
        for (ax, metric) in zip(row, ('keypoints', 'repeatability', 'detection_ms')):
            ax.bar(range(len(d)), d[metric] * (100 if metric == 'repeatability' else 1), color='#538fa2')
            ax.set_xticks(range(len(d)), d.index, rotation=55, ha='right')
            ax.set_title(scope + ' | ' + metric)
            if metric == 'detection_ms':
                ax.set_yscale('log')
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    brief_groups = brief.groupby(['dataset', 'category', 'strategy']).agg(pairs=('pair', 'size'), precision=('precision', 'mean'), recall=('recall', 'mean'), pmr=('pmr', 'mean'), matching_score=('matching_score', 'mean'), description_ms=('description_ms_image1', 'mean'), matching_ms=('matching_ms', 'mean')).reset_index()
    outputs.table(brief_groups)
    (fig, axes) = plt.subplots(1, 3, figsize=(15, 4.5))
    for (ax, (dataset, scope)) in zip(axes, [('hpatches', 'illumination'), ('hpatches', 'viewpoint'), ('graf', 'viewpoint')]):
        d = brief[(brief.dataset == dataset) & (brief.category == scope)].pivot(index='pair', columns='strategy', values='matching_score')
        for (pair, row) in d.iterrows():
            ax.plot([0, 1], 100 * row[['uniform', 'gaussian']], 'o-', color='grey', alpha=0.45)
        ax.plot([0, 1], 100 * d[['uniform', 'gaussian']].mean(), 'o-', color='#ca6f43', lw=3, label='Pair mean')
        ax.set(xticks=[0, 1], xticklabels=['uniform', 'gaussian'], ylabel='Matching score (%)', title=dataset + ' / ' + scope)
        ax.grid(alpha=0.15)
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    b = brief.groupby('strategy').matching_score.mean()

    # 23. qualitative_examples
    outputs.section('23_qualitative_examples')

    def qualitative_path(config, pair, kind):
        (method, strategy) = config.split('/')
        route = {'bf_ratio': ('ratio', 'ratio'), 'bf_crosscheck': ('crosscheck', 'crosscheck'), 'lightglue': ('lightglue', 'lightglue'), 'superglue': ('superglue', 'superglue')}[strategy]
        return RESULTS / route[0] / 'graf/figures' / method / route[1] / pair / (kind + '.png')
    keypoint_configs = [f'{m}/bf_ratio' for m in ('sift', 'orb', 'kaze', 'fast_brief', 'fast_brisk', 'fast_freak', 'superpoint')] + ['sift_lightglue/lightglue', 'superpoint_lightglue/lightglue', 'superpoint_superglue/superglue']
    (fig, axes) = plt.subplots(5, 2, figsize=(13, 20))
    for (ax, config) in zip(axes.flat, keypoint_configs):
        p = qualitative_path(config, 'graf_1_to_2', 'keypoints1')
        if p.exists():
            remember(p)
            ax.imshow(plt.imread(p))
            ax.set_title(label(config))
        else:
            ax.text(0.5, 0.5, 'Saved figure unavailable', ha='center')
        ax.axis('off')
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    (fig, axes) = plt.subplots(4, 3, figsize=(19, 12))
    for (row, config) in zip(axes, ['sift/bf_ratio', 'fast_brief/bf_ratio', 'orb/bf_ratio', 'superpoint_lightglue/lightglue']):
        for (ax, kind) in zip(row, ('correct', 'incorrect', 'ransac_inliers')):
            p = qualitative_path(config, 'graf_1_to_4', kind)
            if p.exists():
                remember(p)
                ax.imshow(plt.imread(p))
            else:
                ax.text(0.5, 0.5, 'Saved figure unavailable', ha='center')
            ax.set_title(label(config) + ' | ' + kind)
            ax.axis('off')
    fig.tight_layout()
    outputs.save_figures()
    plt.close(fig)
    outputs.table(graf_stats[graf_stats.is_primary][['config', 'pair_count', 'precision_mean', 'matching_score_mean', 'n_correct_mean', 'accuracy_5px_mean', 'homography_error_px_mean', 'ransac_inliers_mean', 'ransac_reprojection_error_px_mean', 'pair_stage_total_ms_mean']])

    # 24. configuration_comparison
    outputs.section('24_configuration_comparison')

    def compare_configs(first='sift/bf_crosscheck', second='superpoint_lightglue/lightglue', scope='viewpoint'):
        tables = [learned_pairs, bf_pairs, pipeline_pairs]
        for source in tables:
            d = source[(source['first'] == first) & (source['second'] == second) & source.scope.eq(scope)].copy()
            if len(d):
                break
            reverse = source[(source['first'] == second) & (source['second'] == first) & source.scope.eq(scope)].copy()
            if len(reverse):
                d = reverse.copy()
                d[['first', 'second']] = d[['second', 'first']].to_numpy()
                for (a, b) in [('first_valid_count', 'second_valid_count'), ('first_paired_mean', 'second_paired_mean')]:
                    d[[a, b]] = d[[b, a]].to_numpy()
                d['delta_second_minus_first_mean'] = -reverse.delta_second_minus_first_mean
                d['ci95_low'] = -reverse.ci95_high
                d['ci95_high'] = -reverse.ci95_low
                break
        if first == second:
            return
        if not len(d):
            return
        d = d[d.metric.isin(['accuracy_3px', 'accuracy_5px', 'precision', 'recall', 'pmr', 'matching_score', 'n_correct', 'homography_error_px', 'matching_ms', 'pair_stage_total_ms'])]
        d['interpretation'] = d.apply(lambda r: ('second lower' if r.ci95_high < 0 else 'second higher' if r.ci95_low > 0 else 'direction unresolved') + ('; lower is better' if r.metric in LOWER_BETTER else '; higher is better'), axis=1)
        outputs.table(d[['first', 'second', 'metric', 'first_paired_mean', 'second_paired_mean', 'delta_second_minus_first_mean', 'ci95_low', 'ci95_high', 'paired_valid_count', 'matcher_only', 'interpretation']])

    def scope_chart(scope='viewpoint', metric='accuracy_5px', include_controls=False):
        d = hp_stats[hp_stats.scope.eq(scope) & (hp_stats.is_primary if not include_controls else True)].copy()
        d = d.sort_values(metric + '_mean', ascending=metric not in LOWER_BETTER)
        factor = 100 if metric in PERCENT else 1
        (fig, ax) = plt.subplots(figsize=(11, 7))
        ax.barh(np.arange(len(d)), d[metric + '_mean'] * factor, color=[COLORS[c] for c in d.config])
        ax.set_yticks(np.arange(len(d)), d.config.map(label))
        ax.set_title(scope + ' | ' + PRETTY.get(metric, metric))
        ax.set_xlabel('Percent (%)' if metric in PERCENT else PRETTY.get(metric, metric))
        fig.tight_layout()
        outputs.save_figures()
        plt.close(fig)

    def one_curve(kind='rotation', metric='accuracy_5px', configs=tuple(FOCUS)):
        (fig, ax) = plt.subplots(figsize=(11, 5))
        factor = 100 if metric in PERCENT else 1
        for config in configs:
            d = syn_stats[syn_stats.config.eq(config) & syn_stats.transformation_type.eq(kind)].sort_values('transformation_strength')
            ax.plot(d.transformation_strength, d[metric + '_mean'] * factor, 'o-', label=label(config), color=COLORS[config])
            if metric + '_ci95_low' in d:
                ax.fill_between(d.transformation_strength.to_numpy(), factor * d[metric + '_ci95_low'].to_numpy(), factor * d[metric + '_ci95_high'].to_numpy(), color=COLORS[config], alpha=0.07)
        ax.set(title=kind + ' | descriptive source-cluster intervals', xlabel=TYPE_AXIS[kind], ylabel=PRETTY.get(metric, metric) + (' (%)' if metric in PERCENT else ''))
        ax.legend(ncol=2)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        outputs.save_figures()
        plt.close(fig)

    def budget_filter(scope='viewpoint', budget_ms=100, cpu_only=False, memory_mib=4):
        d = primary_scope(scope).merge(devices, on='config')
        d = d[(d.pair_stage_total_ms_mean <= budget_ms) & (d.descriptor_pair_bytes_mean / 2 ** 20 <= memory_mib)]
        if cpu_only:
            d = d[d.extraction_device.eq('cpu') & d.matching_device.eq('cpu')]
        outputs.table(d.sort_values('accuracy_5px_mean', ascending=False)[['config', 'accuracy_5px_mean', 'accuracy_5px_ci95_low', 'accuracy_5px_ci95_high', 'n_correct_mean', 'failure_count', 'pair_stage_total_ms_mean', 'descriptor_pair_bytes_mean', 'extraction_device', 'matching_device']])
    scope_chart()
    one_curve()
    compare_configs()
    budget_filter()

    # 25. conclusions
    outputs.section('25_conclusions')

    conclusions = []
    for scope in ('illumination', 'viewpoint'):
        d = primary_scope(scope).merge(devices, on='config')
        (names, value) = leaders(d, 'accuracy_5px')
        conclusions.append({'问题': scope + '：优先几何准确率', '结论': f'{names} 点估计最高，H<=5px={100 * value:.2f}%', '限制': '需看配对 CI；失败纳入分母；不代表所有 pairs 胜出'})
        cpu = d[d.extraction_device.eq('cpu') & d.matching_device.eq('cpu')]
        (names, value) = leaders(cpu, 'pair_stage_total_ms')
        conclusions.append({'问题': scope + '：最低 CPU 阶段成本', '结论': f'{names}，{value:.2f} ms/pair', '限制': '不是完整实时帧率；旋转/尺度适用性另查'})
    for kind in ('rotation', 'scale', 'brightness', 'contrast', 'gamma'):
        d = endpoint_stats[endpoint_stats.is_primary & endpoint_stats.transformation_type.eq(kind)]
        (names, value) = leaders(d, 'matching_score', 4)
        conclusions.append({'问题': kind + '：端点匹配恢复', '结论': f'{names} matching score 点估计最高：{100 * value:.2f}%', '限制': '固定八个来源；匹配恢复最高不保证全图 H 最准'})
    outputs.table(pd.DataFrame(conclusions))
    direction = []
    for (source, family) in [(bf_pairs, 'BF control'), (learned_pairs, 'Learned matcher control')]:
        d = source[source.scope.eq('viewpoint') & source.metric.eq('accuracy_5px')]
        for row in d.itertuples():
            direction.append({'family': family, 'first': row.first, 'second': row.second, 'delta pp': 100 * row.delta_second_minus_first_mean, 'CI low pp': 100 * row.ci95_low, 'CI high pp': 100 * row.ci95_high, '当前方向证据': 'second 优势' if row.ci95_low > 0 else 'first 优势' if row.ci95_high < 0 else '区间跨/触零，方向未明确'})
    outputs.table(pd.DataFrame(direction))

    # 26. input_integrity
    outputs.section('26_input_integrity')

    changed = [str(path.relative_to(ROOT)) for (path, expected) in INPUT_HASHES.items() if sha256(path) != expected]
    assert not changed, f'Input files changed during plotting: {changed}'
    assert len(hp) == 9860 and len(syn) == 5440 and (len(graf) == 34)
    return outputs.finish()


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results/part1-17x40-v1")
    parser.add_argument("--analysis-root", type=Path, default=ROOT / "docs/part2_selection")
    parser.add_argument("--output", type=Path, help="New directory; defaults to RESULTS/visualizations")
    args = parser.parse_args()
    generate_plots(args.results_root, args.analysis_root, args.output)


if __name__ == "__main__":
    main()
