"""Recompute Part 1 report statistics and overview plots from saved CSVs.

Uses the complete part1-17x40-v1 inventory. No image experiment is rerun.
Writes to a fresh output directory; existing analysis tables are preserved.
"""
from __future__ import annotations
import hashlib
import itertools
import json
import platform
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B = 2000
SEED = 0
BF = ['sift', 'orb', 'kaze', 'fast_brief', 'fast_brisk', 'fast_freak', 'superpoint']
EXPECTED = {f'{m}/bf_{s}' for m in BF for s in ['ratio', 'crosscheck']} | {'sift_lightglue/lightglue', 'superpoint_lightglue/lightglue', 'superpoint_superglue/superglue'}
ENDPOINTS = {'rotation': [-90.0, 90.0], 'scale': [0.5, 2.0], 'translation_x': [-0.25, 0.25], 'translation_y': [-0.25, 0.25], 'shear': [-0.25, 0.25], 'perspective': [-0.12, 0.12], 'brightness': [-60.0, 60.0], 'contrast': [0.6, 1.4], 'gamma': [0.6, 1.6]}
BASE = ['precision', 'recall', 'pmr', 'matching_score', 'n_correct', 'n_putative', 'n_features', 'n_correspondences', 'detector_repeatability', 'feature_repeatability', 'homography_success', 'accuracy_3px', 'accuracy_5px', 'failure_rate', 'homography_error_px', 'ransac_inliers', 'ransac_inlier_ratio', 'ransac_reprojection_error_px', 'matching_ms', 'extraction_pair_ms', 'pair_stage_total_ms', 'descriptor_dim', 'bytes_per_descriptor', 'descriptor_pair_bytes', 'correct_lt4', 'correct_lt10', 'correct_lt50']
STAGES = [f'{s}_ms_image{i}' for s in ['detection', 'description', 'joint_extraction'] for i in [1, 2]]
SYN_EXTRA = ['overlap_ratio', 'support_overlap_ratio', 'target_valid_ratio', 'features_before_mask_image1', 'features_before_mask_image2', 'features_image1_total', 'features_image2_total', 'retained_fraction_image1', 'retained_fraction_image2', 'photometric_clipped_fraction', 'photometric_saturated_fraction']
CI_METRICS = ['accuracy_3px', 'accuracy_5px', 'homography_success', 'failure_rate', 'precision', 'recall', 'matching_score', 'n_correct', 'ransac_inliers', 'homography_error_px', 'matching_ms', 'pair_stage_total_ms']
PAIRED_METRICS = CI_METRICS + ['pmr', 'n_putative', 'ransac_inlier_ratio', 'ransac_reprojection_error_px']
WEIGHTS = {}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda : f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write_csv(folder, name, rows):
    OUT = Path(folder)
    d = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    d.to_csv(OUT / name, index=False, encoding='utf-8-sig', float_format='%.12g')
    return d

def derive(d):
    d = d.copy()
    d['config'] = d.method + '/' + d.matching_strategy
    assert d.homography_success.notna().all()
    d['homography_success'] = d.homography_success.astype(float)
    for t in [3, 5]:
        d[f'accuracy_{t}px'] = (d.homography_success.eq(1) & d.homography_error_px.le(t)).astype(float)
    d['failure_rate'] = 1 - d.homography_success
    classic = d[[c for c in STAGES if 'joint' not in c]].sum(axis=1, min_count=4)
    joint = d[[c for c in STAGES if 'joint' in c]].sum(axis=1, min_count=2)
    assert not (classic.notna() & joint.notna()).any()
    d['extraction_pair_ms'] = classic.combine_first(joint)
    d['pair_stage_total_ms'] = d[['extraction_pair_ms', 'matching_ms']].sum(axis=1, min_count=2)
    d['descriptor_pair_bytes'] = d.descriptor_memory_bytes_image1 + d.descriptor_memory_bytes_image2
    for t in [4, 10, 50]:
        d[f'correct_lt{t}'] = d.n_correct.lt(t).astype(float)
    for i in [1, 2]:
        if f'features_before_mask_image{i}' in d:
            d[f'retained_fraction_image{i}'] = d[f'features_image{i}_total'] / d[f'features_before_mask_image{i}'].replace(0, np.nan)
    return d

def cluster_intervals(d, metrics, cluster, stratify=None):
    """Mean valid rows; resample whole clusters; overall HP preserves I/V counts.

    NaNs remain absent from numerator/denominator. Conditional error can have
    fewer paired rows than success or threshold accuracy. CIs are descriptive,
    percentile 95%, unadjusted for multiple comparisons, NOT tests of dominance.
    """
    columns = [cluster] + ([stratify] if stratify else [])
    units = d[columns].drop_duplicates().sort_values(columns).reset_index(drop=True)
    ids = {str(v): i for (i, v) in enumerate(units[cluster])}
    ix = d[cluster].astype(str).map(ids).to_numpy()
    key = (tuple(units[cluster].astype(str)), tuple(units[stratify]) if stratify else ())
    if key not in WEIGHTS:
        rng = np.random.default_rng(SEED)
        weights = np.zeros((B, len(units)), dtype=np.int64)
        strata = units.groupby(stratify, sort=True).indices.values() if stratify else [np.arange(len(units))]
        for indices in strata:
            n = len(indices)
            weights[:, indices] = rng.multinomial(n, np.full(n, 1 / n), size=B)
        WEIGHTS[key] = weights
    weights = WEIGHTS[key]
    vals = d[metrics].to_numpy(dtype=float)
    valid = np.isfinite(vals)
    sums = np.zeros((len(units), len(metrics)))
    counts = np.zeros_like(sums)
    np.add.at(sums, ix, np.where(valid, vals, 0))
    np.add.at(counts, ix, valid.astype(float))
    (numer, denom) = (weights @ sums, weights @ counts)
    boot = np.divide(numer, denom, out=np.full_like(numer, np.nan), where=denom > 0)
    result = {}
    for (j, m) in enumerate(metrics):
        total_n = counts[:, j].sum()
        valid_clusters = int(np.count_nonzero(counts[:, j]))
        finite = boot[:, j][np.isfinite(boot[:, j])]
        (lo, hi) = np.quantile(finite, [0.025, 0.975]) if valid_clusters >= 2 and len(finite) else [np.nan, np.nan]
        loo_den = total_n - counts[:, j]
        loo = np.divide(sums[:, j].sum() - sums[:, j], loo_den, out=np.full(len(units), np.nan), where=loo_den > 0)
        loo = loo[counts[:, j] > 0]
        result[m] = {'ci95_low': lo, 'ci95_high': hi, 'cluster_count': len(units), 'valid_cluster_count': valid_clusters, 'bootstrap_valid_replicates': len(finite), 'leave_one_cluster_out_min': np.min(loo) if len(loo) else np.nan, 'leave_one_cluster_out_max': np.max(loo) if len(loo) else np.nan}
    return result

def summary(d, cluster, stratify=None):
    metrics = [m for m in BASE + STAGES + SYN_EXTRA if m in d and d[m].dtype.kind in 'biuf']
    result = {'pair_count': len(d), 'cluster_count': d[cluster].nunique(), 'failure_count': int(d.failure_rate.sum()), 'invalid_error_count': int(d.homography_error_px.isna().sum()), 'empty_matches_count': int(d.n_putative.eq(0).sum())}
    for m in metrics:
        v = d[m].dropna()
        result.update({f'{m}_mean': v.mean() if len(v) else np.nan, f'{m}_median': v.median() if len(v) else np.nan, f'{m}_std': v.std() if len(v) > 1 else np.nan, f'{m}_valid_count': len(v)})
    ci = cluster_intervals(d, CI_METRICS, cluster, stratify)
    for (m, values) in ci.items():
        result.update({f'{m}_{k}': v for (k, v) in values.items()})
    errors = d.homography_error_px.dropna().sort_values()
    for q in [0.9, 0.95, 0.99, 1.0]:
        result[f'homography_error_p{int(q * 100)}_px'] = errors.quantile(q) if len(errors) else np.nan
    if len(errors):
        tail_n = max(1, int(np.ceil(0.01 * len(errors))))
        result['error_top1pct_count'] = tail_n
        result['error_top1pct_sum_share'] = errors.iloc[-tail_n:].sum() / errors.sum() if errors.sum() else np.nan
        result['error_mean_without_max_diagnostic_px'] = errors.iloc[:-1].mean()
    return result

def paired(a, b, cluster, stratify=None, matcher_only=False):
    key = 'synthetic_pair_id' if 'synthetic_pair_id' in a and a.dataset.iloc[0] == 'synthetic' else 'pair'
    d = a.merge(b, on=key, suffixes=('_first', '_second'), validate='one_to_one')
    assert len(d) == len(a) == len(b), 'Unpaired candidate inventory'
    if matcher_only:
        for k in ['feature_sha256_image1', 'feature_sha256_image2', 'extraction_id_image1', 'extraction_id_image2']:
            assert d[k + '_first'].equals(d[k + '_second']), f'Feature control differs: {k}'
    deltas = pd.DataFrame({cluster: d[cluster + '_first']})
    if stratify:
        deltas[stratify] = d[stratify + '_first']
    for m in PAIRED_METRICS:
        deltas[m] = d[m + '_second'] - d[m + '_first']
    cis = cluster_intervals(deltas, PAIRED_METRICS, cluster, stratify)
    rows = []
    for m in PAIRED_METRICS:
        (first, second) = (d[m + '_first'], d[m + '_second'])
        ok = first.notna() & second.notna()
        v = deltas.loc[ok, m]
        rows.append({'metric': m, 'pair_count': len(d), 'first_valid_count': first.notna().sum(), 'second_valid_count': second.notna().sum(), 'paired_valid_count': int(ok.sum()), 'first_marginal_mean': first.mean(), 'second_marginal_mean': second.mean(), 'first_paired_mean': first[ok].mean(), 'second_paired_mean': second[ok].mean(), 'delta_second_minus_first_mean': v.mean(), 'delta_median': v.median() if len(v) else np.nan, 'second_greater_count': int(v.gt(0).sum()), 'tie_count': int(v.eq(0).sum()), 'second_less_count': int(v.lt(0).sum()), 'matcher_only': matcher_only, **cis[m]})
    return rows

def pareto(d, objectives):
    x = np.column_stack([d[c].to_numpy() * direction for (c, direction) in objectives])
    (flags, dominated_by) = ([], [])
    for i in range(len(x)):
        dominates = (x >= x[i]).all(axis=1) & (x > x[i]).any(axis=1)
        flags.append(not dominates.any())
        dominated_by.append(';'.join(d.loc[dominates, 'config']))
    return (flags, dominated_by)

def label(config):
    return config.replace('superpoint_lightglue/lightglue', 'SP+LG').replace('superpoint_superglue/superglue', 'SP+SG').replace('sift_lightglue/lightglue', 'RootSIFT+LG').replace('/bf_crosscheck', ' CC').replace('/bf_ratio', ' R').replace('superpoint', 'SP').replace('fast_', 'FAST+').replace('sift', 'SIFT').replace('orb', 'ORB').replace('kaze', 'KAZE')

def figures(hp, severe, levels, rank, folder):
    OUT = Path(folder)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    configs = sorted(EXPECTED)
    (fig, ax) = plt.subplots(figsize=(10, 8))
    for (cat, off, color) in [('illumination', 0.13, '#d88723'), ('viewpoint', -0.13, '#176d91')]:
        z = hp[hp.scope.eq(cat)].set_index('config').loc[configs]
        vals = z.accuracy_5px_mean.to_numpy() * 100
        ax.errorbar(vals, np.arange(17) + off, xerr=np.vstack([vals - z.accuracy_5px_ci95_low.to_numpy() * 100, z.accuracy_5px_ci95_high.to_numpy() * 100 - vals]), fmt='o', ms=4, capsize=2, color=color, label=cat)
    ax.set_yticks(np.arange(17), [label(c) for c in configs])
    ax.invert_yaxis()
    ax.set(xlabel='Homography error <=5px (% of ALL pairs, including failures)', title='HPatches: 57 illumination / 59 viewpoint sequence clusters; 95% bootstrap CI')
    ax.legend()
    ax.grid(axis='x', alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / 'hpatches_accuracy.png', dpi=170)
    plt.close(fig)
    (fig, ax) = plt.subplots(figsize=(11, 7))
    for (_, r) in rank.iterrows():
        cuda = r.matching_device != 'cpu'
        front = r.pareto_view_accuracy_cost
        ax.scatter(r.viewpoint_pair_stage_total_ms_mean, r.viewpoint_accuracy_5px_mean * 100, marker='s' if cuda else 'o', color='#c85139' if cuda else '#176d91', s=65 if front else 25)
        ax.annotate(label(r.config), (r.viewpoint_pair_stage_total_ms_mean, r.viewpoint_accuracy_5px_mean * 100), xytext=(4, 4), textcoords='offset points', fontsize=8)
    ax.set(xscale='log', xlabel='Mean extraction-pair + matching stage time (ms; excludes RANSAC/I/O)', ylabel='Viewpoint homography accuracy <=5px (%)', title='Local cost: CPU matching circles / CUDA matching squares; larger = point Pareto')
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(OUT / 'pareto_viewpoint_cost.png', dpi=170)
    plt.close(fig)
    heat = severe[severe.is_primary].pivot(index='config', columns='transformation_type', values='accuracy_5px_mean').loc[configs, list(ENDPOINTS)]
    (fig, ax) = plt.subplots(figsize=(12, 8))
    im = ax.imshow(heat, vmin=0, vmax=1, cmap='YlGnBu', aspect='auto')
    ax.set_xticks(np.arange(9), ['rotation\n±90°', 'scale\n0.5/2', 'trans X\n±0.25W', 'trans Y\n±0.25H', 'shear\n±0.25', 'perspective\n±0.12', 'brightness\n±60', 'contrast\n0.6/1.4', 'gamma\n0.6/1.6'])
    ax.set_yticks(np.arange(17), [label(c) for c in configs])
    for i in range(17):
        for j in range(9):
            ax.text(j, i, f'{heat.iloc[i, j] * 100:.0f}', ha='center', va='center', color='white' if heat.iloc[i, j] > 0.65 else 'black', fontsize=8)
    ax.set_title('Endpoint accuracy <=5px (%) — separate physical types; 16 pairs / 8 source clusters per cell')
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(OUT / 'synthetic_endpoint_accuracy.png', dpi=170)
    plt.close(fig)
    (fig, axes) = plt.subplots(3, 3, figsize=(16, 12))
    colors = plt.get_cmap('tab20')(np.linspace(0, 1, 17))
    for (ax, (typ, endpoints)) in zip(axes.flat, ENDPOINTS.items()):
        for (config, color) in zip(configs, colors):
            d = levels[levels.config.eq(config) & levels.transformation_type.eq(typ)].sort_values('transformation_strength')
            ax.plot(d.transformation_strength, d.matching_score_mean, marker='o', ms=2, lw=0.8, color=color, label=label(config))
            identity = levels[levels.config.eq(config) & levels.transformation_type.eq('identity')].iloc[0]
            x0 = 1 if typ in ['scale', 'contrast', 'gamma'] else 0
            ax.scatter([x0], [identity.matching_score_mean], s=12, marker='x', color=color)
        ax.set(title=typ, xlabel='Type-specific parameter (signed; identity x = reference)', ylabel='Matching score')
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.15)
    (handles, labels) = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=6, fontsize=8)
    fig.suptitle('Saved synthetic curves: 8 sources per level; do not compare severity between types')
    fig.tight_layout(rect=[0, 0.09, 1, 0.96])
    fig.savefig(OUT / 'synthetic_matching_curves.png', dpi=170)
    plt.close(fig)

def analyze(results_root, output):
    RESULTS = Path(results_root).resolve()
    OUT = Path(output).resolve()
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'Choose a new --output directory: {OUT}')
    OUT.mkdir(parents=True, exist_ok=True)
    WEIGHTS.clear()
    raw_files = sorted(RESULTS.rglob('part1_raw_results.csv'))
    if len(raw_files) != 14:
        raise ValueError('This analysis expects the complete Part 1 17x40 protocol (14 raw CSVs)')
    input_hashes = {p: sha(p) for p in raw_files}
    raw = pd.concat([pd.read_csv(p) for p in raw_files], ignore_index=True)
    data = {k: derive(d) for (k, d) in raw.groupby('dataset', sort=True)}
    inventory = []
    for (ds, primary_n, aux_n, unit_n) in [('hpatches', 9860, 1160, 580), ('synthetic', 5440, 640, 320), ('graf', 34, 4, 2)]:
        d = data[ds]
        primary = d[d.is_primary]
        assert len(primary) == primary_n and len(d) - len(primary) == aux_n
        assert set(primary.config) == EXPECTED
        key = 'synthetic_pair_id' if ds == 'synthetic' else 'pair'
        assert not d.duplicated(['config', key]).any()
        assert primary.groupby('config').size().eq(unit_n).all()
        assert np.isinf(d.select_dtypes(include='number').to_numpy(dtype=float)).sum() == 0
        inventory.append({'dataset': ds, 'primary_records': primary_n, 'auxiliary_records': aux_n, 'units_per_config': unit_n})
    hp_all = []
    for (config, d) in data['hpatches'].groupby('config', sort=True):
        for (scope, sub) in [('overall', d), *list(d.groupby('category', sort=True))]:
            hp_all.append({'config': config, 'method': d.method.iloc[0], 'matching_strategy': d.matching_strategy.iloc[0], 'scope': scope, 'is_primary': bool(d.is_primary.iloc[0]), **summary(sub, 'sequence', 'category' if scope == 'overall' else None)})
    hp = write_csv(OUT, 'hpatches_metrics.csv', hp_all)
    levels = []
    severe = []
    source_means = []
    for ((config, typ, level), d) in data['synthetic'].groupby(['config', 'transformation_type', 'transformation_strength'], sort=True):
        levels.append({'config': config, 'transformation_type': typ, 'transformation_strength': level, 'is_primary': bool(d.is_primary.iloc[0]), 'baseline_reference': typ == 'identity', **summary(d, 'source_image')})
    for (config, d) in data['synthetic'].groupby('config', sort=True):
        for (typ, endpoints) in ENDPOINTS.items():
            sub = d[d.transformation_type.eq(typ) & d.transformation_strength.isin(endpoints)]
            assert len(sub) == 16 and sub.source_image.nunique() == 8
            severe.append({'config': config, 'transformation_type': typ, 'endpoint_parameters': json.dumps(endpoints), 'is_primary': bool(d.is_primary.iloc[0]), **summary(sub, 'source_image')})
            for (source, s) in sub.groupby('source_image', sort=True):
                source_means.append({'config': config, 'transformation_type': typ, 'source_image': source, 'pair_count': len(s), **{m + '_mean': s[m].mean() for m in ['accuracy_5px', 'matching_score', 'n_correct', 'overlap_ratio', 'support_overlap_ratio']}})
    levels = write_csv(OUT, 'synthetic_level_metrics.csv', levels)
    severe = write_csv(OUT, 'synthetic_endpoint_metrics.csv', severe)
    write_csv(OUT, 'synthetic_source_endpoint_means.csv', source_means)

    def hp_pairs(pairs, matcher_only):
        rows = []
        for (first, second) in pairs:
            a = data['hpatches'][data['hpatches'].config.eq(first)]
            b = data['hpatches'][data['hpatches'].config.eq(second)]
            for scope in ['overall', 'illumination', 'viewpoint']:
                x = a if scope == 'overall' else a[a.category.eq(scope)]
                y = b if scope == 'overall' else b[b.category.eq(scope)]
                for r in paired(x, y, 'sequence', 'category' if scope == 'overall' else None, matcher_only):
                    rows.append({'first': first, 'second': second, 'scope': scope, **r})
        return rows
    bf_pairs = [(f'{m}/bf_ratio', f'{m}/bf_crosscheck') for m in BF]
    write_csv(OUT, 'bf_paired_differences.csv', hp_pairs(bf_pairs, True))
    controls = list(itertools.combinations(['superpoint/bf_ratio', 'superpoint/bf_crosscheck', 'superpoint_lightglue/lightglue', 'superpoint_superglue/superglue'], 2)) + list(itertools.combinations(['sift_compatible_bf/bf_ratio', 'sift_compatible_bf/bf_crosscheck', 'sift_lightglue/lightglue'], 2))
    write_csv(OUT, 'learned_matcher_controls.csv', hp_pairs(controls, True))
    write_csv(OUT, 'pipeline_paired_differences.csv', hp_pairs(list(itertools.combinations(sorted(EXPECTED), 2)), False))
    synth_pairs = []
    for (first, second) in bf_pairs + controls:
        a = data['synthetic'][data['synthetic'].config.eq(first)]
        b = data['synthetic'][data['synthetic'].config.eq(second)]
        for (typ, endpoints) in ENDPOINTS.items():
            x = a[a.transformation_type.eq(typ) & a.transformation_strength.isin(endpoints)]
            y = b[b.transformation_type.eq(typ) & b.transformation_strength.isin(endpoints)]
            for r in paired(x, y, 'source_image', matcher_only=True):
                synth_pairs.append({'first': first, 'second': second, 'transformation_type': typ, **r})
    write_csv(OUT, 'synthetic_paired_endpoint_differences.csv', synth_pairs)
    graf = []
    for (config, d) in data['graf'].groupby('config', sort=True):
        graf.append({'config': config, 'is_primary': bool(d.is_primary.iloc[0]), **summary(d, 'sequence')})
    write_csv(OUT, 'graf_metrics.csv', graf)
    rankings = []
    for config in sorted(EXPECTED):
        h = hp[hp.config.eq(config)]
        d = data['hpatches'][data['hpatches'].config.eq(config)]
        r = {'config': config, 'method': d.method.iloc[0], 'matching_strategy': d.matching_strategy.iloc[0], 'detector': d.detector.iloc[0], 'descriptor': d.descriptor.iloc[0], 'feature_source': d.feature_source.iloc[0], 'descriptor_dtype': d.descriptor_dtype.iloc[0], 'extraction_device': d.extraction_device.iloc[0], 'matching_device': d.matching_device.iloc[0]}
        for (_, s) in h.iterrows():
            r.update({s.scope + '_' + k: v for (k, v) in s.items() if k not in ['config', 'method', 'matching_strategy', 'scope', 'is_primary']})
        for typ in ['rotation', 'scale']:
            s = severe[(severe.config == config) & (severe.transformation_type == typ)].iloc[0]
            for m in ['accuracy_5px_mean', 'accuracy_5px_ci95_low', 'accuracy_5px_ci95_high', 'matching_score_mean', 'pair_count', 'cluster_count']:
                r['endpoint_' + typ + '_' + m] = s[m]
        rankings.append(r)
    rank = pd.DataFrame(rankings)
    directions = {'viewpoint_accuracy_5px_mean': 1, 'viewpoint_accuracy_3px_mean': 1, 'overall_failure_rate_mean': -1, 'overall_n_correct_mean': 1, 'viewpoint_n_correct_mean': 1, 'overall_pair_stage_total_ms_mean': -1, 'viewpoint_pair_stage_total_ms_mean': -1, 'overall_descriptor_pair_bytes_mean': -1, 'endpoint_rotation_accuracy_5px_mean': 1, 'endpoint_scale_accuracy_5px_mean': 1}
    for (c, direction) in directions.items():
        rank[c + '_rank'] = rank[c].rank(method='min', ascending=direction < 0).astype(int)
    objectives = [('viewpoint_accuracy_5px_mean', 1), ('viewpoint_pair_stage_total_ms_mean', -1)]
    (rank['pareto_view_accuracy_cost'], rank['dominated_by_view_accuracy_cost']) = pareto(rank, objectives)
    broad = objectives + [('overall_failure_rate_mean', -1), ('viewpoint_n_correct_mean', 1), ('endpoint_rotation_accuracy_5px_mean', 1), ('endpoint_scale_accuracy_5px_mean', 1)]
    (rank['pareto_geometry_reliability_cost'], rank['dominated_by_geometry_reliability_cost']) = pareto(rank, broad)
    cpu = rank[rank.matching_device.eq('cpu') & rank.extraction_device.eq('cpu')].copy()
    (cpu['flag'], _) = pareto(cpu, objectives)
    rank['pareto_all_cpu_view_accuracy_cost'] = rank.config.map(cpu.set_index('config')['flag'])
    write_csv(OUT, 'CONFIGURATION_RANKING.csv', rank)
    unique = []
    for (ds, d) in data.items():
        sides = []
        for i in [1, 2]:
            cols = {f'extraction_id_image{i}': 'extraction_id', f'image{i}': 'image', **{f'{s}_ms_image{i}': s + '_ms' for s in ['detection', 'description', 'joint_extraction']}}
            sides.append(d[list(cols) + ['feature_source', 'extraction_device']].rename(columns=cols))
        e = pd.concat(sides, ignore_index=True)
        for (k, s) in e.groupby('extraction_id', sort=True):
            for c in ['detection_ms', 'description_ms', 'joint_extraction_ms']:
                assert s[c].nunique(dropna=False) == 1, (k, c)
            unique.append({'dataset': ds, **s.iloc[0].to_dict(), 'reused_row_sides': len(s)})
    write_csv(OUT, 'unique_extraction_measurements.csv', unique)
    figures(hp[hp.is_primary], severe, levels, rank, OUT)
    z = pd.read_csv(OUT / 'bf_paired_differences.csv')
    z = z[z.scope.eq('viewpoint') & z.metric.eq('accuracy_5px')]
    (fig, ax) = plt.subplots(figsize=(8, 5))
    v = z.delta_second_minus_first_mean.to_numpy() * 100
    ax.errorbar(v, np.arange(len(z)), xerr=np.vstack([v - z.ci95_low.to_numpy() * 100, z.ci95_high.to_numpy() * 100 - v]), fmt='o', capsize=3)
    ax.set_yticks(np.arange(len(z)), [label(c).replace(' R', '') for c in z['first']])
    ax.axvline(0, color='gray', lw=1)
    ax.set(xlabel='Cross-check minus Ratio: viewpoint <=5px accuracy (percentage points)', title='Paired 295 pairs; resample 59 complete sequences; 95% descriptive CI')
    fig.tight_layout()
    fig.savefig(OUT / 'bf_paired_accuracy.png', dpi=170)
    plt.close(fig)
    if any((sha(path) != expected for (path, expected) in input_hashes.items())):
        raise ValueError('Input results changed during analysis')
    artifacts = {p.name: sha(p) for p in OUT.iterdir() if p.is_file()}
    first_metadata = json.loads(raw_files[0].with_name('metadata.json').read_text(encoding='utf8'))
    provenance = {'protocol': 'part1-17x40-v1', 'analysis_seed': SEED, 'bootstrap_replicates': B, 'bootstrap': 'sequence-cluster; HP overall stratified I/V; synthetic whole source', 'interval': 'descriptive 95% percentile; no CI with fewer than two valid clusters', 'primary_inventory': inventory, 'rank_directions': directions, 'pareto_view_objectives': objectives, 'pareto_broad_objectives': broad, 'git_head': first_metadata.get('git_head', first_metadata.get('code_sha256', 'unknown')), 'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'matplotlib': matplotlib.__version__, 'raw_inputs': {p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix(): h for (p, h) in input_hashes.items()}, 'analysis_artifact_sha256': artifacts}
    (OUT / 'analysis_provenance.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding='utf8')
    print(f'Saved Part 1 analysis tables and five overview figures to {OUT}')
    return OUT


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results/part1-17x40-v1")
    parser.add_argument("--output", type=Path, help="New directory; defaults to RESULTS/analysis")
    args = parser.parse_args()
    analyze(args.results_root, args.output or args.results_root / "analysis")


if __name__ == "__main__":
    main()
