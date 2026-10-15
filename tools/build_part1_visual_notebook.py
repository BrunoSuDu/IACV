"""Build a self-contained saved-result analysis notebook; no experiments are run."""
from pathlib import Path
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'notebooks' / 'PART1_RESULTS_ANALYSIS.ipynb'
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(textwrap.dedent(text).strip()))


md(r"""
# Part 1：场景、配置与性能取舍的完整可视化分析

**现有 Part 1 CSV 已齐全。**本 notebook 读取正式结果及已有、可追溯的统计表，不进行特征提取、匹配、模型推理或 RANSAC，不覆盖任何输入文件。已执行的输出可直接阅读；重新运行时在项目 `.venv` 中选择 Python kernel，然后 **Run All**。

分析覆盖 **全部 17 个主配置**；两个 compatible RootSIFT BF controls 单独用于匹配器消融。中文解释配合英文图轴，便于直接用于报告。

| 想回答的问题 | 位置 |
|---|---|
| 光照和视角变化下哪些配置表现更好？ | §3–7 |
| 更多关键点、更多内点是否一定更准？ | §4、8 |
| Ratio / Cross-check 如何取舍？学习匹配器改进来自哪里？ | §10–12 |
| 旋转、尺度、平移、剪切、透视分别怎样影响结果？ | §13–16 |
| 亮度、对比度、gamma 和裁剪边界有什么影响？ | §14、17 |
| 结论对具体序列、八张合成源图有多敏感？ | §9、18 |
| 速度、描述子内存和准确率如何取舍？ | §19–21 |
| FAST 参数和自写 BRIEF 采样策略有什么影响？ | §22 |
| 正确/错误匹配和关键点的实际例子？ | §23 |
| 按自己的指标、场景和预算筛选配置？ | §24 |
| 哪些结论已经有证据，哪些还不能推断？ | §25–26 |

**阅读原则：**“观测值最高”是这份数据的点估计；只有同一 pair 的比较才能讨论配对差；区间跨零表示方向尚不明确，不能解释为相等。区间是探索性 cluster bootstrap，未经多重比较校正。没有唯一、跨场景的总冠军。
""")

md("""
## 1. 数据加载、身份和完整性

自动寻找项目根目录。已有分析 CSV 的哈希与 `analysis_provenance.json` 比较，原始 CSV 的哈希与同一 provenance 比较；缺文件或身份变化会停止，防止混用旧统计与新实验。这里没有导入实验 pipeline。
""")
code(r"""
from pathlib import Path
import hashlib, json, platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, HTML

def find_root():
    cwd = Path.cwd().resolve()
    candidates = [cwd, *cwd.parents, cwd / 'Assigment1']
    for base in candidates:
        if (base / 'results/part1-17x40-v1').is_dir() and (base / 'docs/part2_selection').is_dir():
            return base
    raise FileNotFoundError('请在 Assigment1 或其 notebooks 目录启动 notebook。')

ROOT = find_root()
RESULTS = ROOT / 'results/part1-17x40-v1'
ANALYSIS = ROOT / 'docs/part2_selection'
PROVENANCE = json.loads((ANALYSIS / 'analysis_provenance.json').read_text(encoding='utf-8'))

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

INPUT_HASHES = {}
def remember(path, expected=None):
    path = Path(path)
    actual = sha256(path)
    if expected is not None and actual != expected:
        raise ValueError(f'输入身份变化：{path}；请先独立审查统计表，不能混用。')
    INPUT_HASHES[path] = actual

remember(ANALYSIS / 'analysis_provenance.json')
raw_paths = sorted(RESULTS.rglob('part1_raw_results.csv'))
assert len(raw_paths) == 14, f'Expected 14 raw CSVs, got {len(raw_paths)}'
for path in raw_paths:
    key = path.relative_to(ROOT).as_posix()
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
raw['descriptor_pair_mib'] = (raw.descriptor_memory_bytes_image1 + raw.descriptor_memory_bytes_image2) / 2**20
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

inventory = raw.groupby(['dataset', 'is_primary']).agg(records=('config','size'), configurations=('config','nunique'), pairs=('pair','nunique'))
assert (len(hp), len(syn), len(graf), int((~raw.is_primary).sum())) == (9860, 5440, 34, 1804)
assert not raw.duplicated(['dataset', 'config', 'pair']).any()
formulas = {'pmr': ('n_putative','n_features'), 'precision': ('n_correct','n_putative'),
            'matching_score': ('n_correct','n_features'), 'recall': ('n_correct','n_correspondences')}
for metric, (numerator, denominator) in formulas.items():
    assert np.allclose(raw[metric], raw[numerator] / raw[denominator].replace(0,np.nan), equal_nan=True)
assert np.isfinite(raw.select_dtypes(include='number').to_numpy()).sum() > 0
assert not np.isinf(raw.select_dtypes(include='number').to_numpy()).any()
display(inventory)
print(f'协议 {PROVENANCE["protocol"]} | Python {platform.python_version()} | NumPy {np.__version__} | pandas {pd.__version__}')
print('原始实验版本：', PROVENANCE['git_head'])
print('数据库存、四项必需指标和输入身份校验通过。')
metadata_path=RESULTS/'ratio/hpatches_classical/metadata.json'
model_metadata_path=RESULTS/'lightglue/hpatches_superpoint/models/superpoint_lightglue.json'
remember(metadata_path);remember(model_metadata_path)
experiment_metadata=json.loads(metadata_path.read_text(encoding='utf-8'))
model_metadata=json.loads(model_metadata_path.read_text(encoding='utf-8'))
display(pd.DataFrame([{'Python':experiment_metadata['python'],'OpenCV':experiment_metadata['opencv'],
 'NumPy':experiment_metadata['numpy'],'SciPy':experiment_metadata['scipy'],
 'GPU':model_metadata['gpu'],'CUDA':model_metadata['cuda'],'device':model_metadata['device']}]))
print('正式实验参数：', {k:experiment_metadata['options'][k] for k in
 ('max_keypoints','warmup','repetitions','seed','threads','ratio','correctness_threshold','ransac_threshold','ransac_max_iters','ransac_confidence')})
""")

md(r"""
## 2. 指标口径、分母与图表工具

| 指标 | 分母/定义 | 解读 |
|---|---|---|
| Detector repeatability | 描述子过滤前、评价区内检测点的最大一对一 GT 对应 / 检测点数 | 检测器稳定性 |
| Feature repeatability | 描述子保留且评价区内点的 GT 对应 / `n_features` | 特征可重复性 |
| PMR | `n_putative / n_features` | 产生初始匹配的比例 |
| Precision | `n_correct / n_putative` | 匹配的正确比例 |
| Matching score | `n_correct / n_features` | 评价区内特征产生正确匹配的比例 |
| Recall | `n_correct / n_correspondences` | 恢复 GT 允许对应的比例；分母随特征配置变化 |
| H accuracy≤3/5px | 满足角点误差阈值的 pair / **全部 pairs** | 失败也进入分母 |
| H error | 源图四角的平均 GT transfer error | 有限估计的条件误差，和内点 residual 不同 |
| Pair stage time | 两图提取 + 匹配 | 排除 I/O、模型初始化、主要搬运、GT、RANSAC、warp、blend |
| Descriptor memory | 描述子数组载荷 | 不包括模型或峰值显存 |

所有平均比例是 **pair 宏平均**。每个 pair 有 score=PMR×precision，但分组后的 mean(score) **一般不等于** mean(PMR)×mean(precision)。零分母留 NaN；联合提取的检测/描述时间 NaN 不填 0。HPatches 区间按序列重采样，Synthetic 按固定八个 source 重采样；重复参数、matcher 或缓存引用不能当新场景。

正式协议：GT matching correctness≤3px，ratio<0.8，一对一；cap2048，full resolution，seed0，OpenCV4线程，2次预热/5次测量；RANSAC阈值3px、maxIters5000、confidence .995。上面的 GPU/版本是实验 metadata 的记录，不是本 notebook 新测的硬件能力。

`CC`=Cross-check，`R`=Ratio，`SP`=SuperPoint，`LG`=LightGlue，`SG`=SuperGlue。图中的百分比以 0–100 表示。
""")
code(r"""
METHOD_LABELS = {'sift':'SIFT','orb':'ORB','kaze':'KAZE','fast_brief':'FAST+BRIEF',
 'fast_brisk':'FAST+BRISK','fast_freak':'FAST+FREAK','superpoint':'SP',
 'sift_lightglue':'RootSIFT+LG','superpoint_lightglue':'SP+LG','superpoint_superglue':'SP+SG',
 'sift_compatible_bf':'RootSIFT control'}
def label(config):
    method, strategy = config.split('/')
    suffix = {'bf_ratio':' R', 'bf_crosscheck':' CC'}.get(strategy, '')
    return METHOD_LABELS[method] + suffix

ORDER = [f'{method}/bf_{strategy}' for method in ('sift','orb','kaze','fast_brief','fast_brisk','fast_freak','superpoint')
         for strategy in ('ratio','crosscheck')] + ['sift_lightglue/lightglue','superpoint_lightglue/lightglue','superpoint_superglue/superglue']
CONTROLS = ['sift_compatible_bf/bf_ratio', 'sift_compatible_bf/bf_crosscheck']
FOCUS = ['sift/bf_crosscheck','orb/bf_crosscheck','fast_freak/bf_crosscheck',
         'superpoint/bf_crosscheck','superpoint_lightglue/lightglue','superpoint_superglue/superglue']
TYPES = ['rotation','scale','translation_x','translation_y','shear','perspective','brightness','contrast','gamma']
TYPE_AXIS = {'rotation':'Angle (degrees)','scale':'Scale factor','translation_x':'dx / width',
 'translation_y':'dy / height','shear':'Shear','perspective':'Perspective strength',
 'brightness':'Brightness offset','contrast':'Contrast factor','gamma':'Gamma exponent'}
PRETTY = {'accuracy_5px':'H accuracy <=5px','accuracy_3px':'H accuracy <=3px','homography_success':'H estimation success',
 'precision':'Precision','recall':'Recall','pmr':'PMR','matching_score':'Matching score',
 'detector_repeatability':'Detector repeatability','feature_repeatability':'Feature repeatability',
 'n_correct':'GT-correct matches','n_features':'Evaluation features','n_putative':'Putative matches',
 'pair_stage_total_ms':'Extraction + matching (ms)','matching_ms':'Matching (ms)',
 'homography_error_px':'Corner transfer error (px)','failure_rate':'Estimation failure rate'}
PERCENT = {'precision','recall','pmr','matching_score','accuracy_3px','accuracy_5px','homography_success',
 'failure_rate','detector_repeatability','feature_repeatability','ransac_inlier_ratio',
 'overlap_ratio','support_overlap_ratio','target_valid_ratio','retained_fraction_image1','retained_fraction_image2',
 'photometric_clipped_fraction','photometric_saturated_fraction'}
LOWER_BETTER = {'failure_rate','homography_error_px','matching_ms','pair_stage_total_ms','extraction_pair_ms',
 'ransac_reprojection_error_px','descriptor_pair_bytes'}
COLORS = dict(zip(ORDER + CONTROLS, plt.get_cmap('tab20')(np.linspace(0,1,len(ORDER)+len(CONTROLS)))))
plt.rcParams.update({'figure.dpi':110,'savefig.dpi':120,'font.family':'DejaVu Sans',
 'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':11,'axes.labelsize':10,
 'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':9})
pd.set_option('display.max_rows', 80)

def table(frame, precision=3):
    view = frame.copy()
    for col in ('config','first','second'):
        if col in view:
            view[col] = view[col].map(label)
    display(view.style.format(precision=precision, na_rep='—').set_properties(**{'font-size':'12px'})
            .set_table_styles([{'selector':'th','props':[('text-align','left')]}]))

def note(text):
    display(Markdown(text))

def heatmap(frame, title, ax=None, percent=False, vmin=None, vmax=None, cmap='YlGnBu', annotate=True):
    if ax is None:
        _, ax = plt.subplots(figsize=(max(7,1.15*len(frame.columns)), max(4,.39*len(frame))))
    values = frame.to_numpy(dtype=float) * (100 if percent else 1)
    im = ax.imshow(np.ma.masked_invalid(values), aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(frame.columns)),frame.columns,rotation=35,ha='right')
    ax.set_yticks(range(len(frame)), [label(x) if '/' in str(x) and str(x).split('/')[0] in METHOD_LABELS else str(x) for x in frame.index])
    ax.set_title(title)
    if annotate:
        midpoint = (np.nanmax(values)+np.nanmin(values))/2 if np.isfinite(values).any() else 0
        for i in range(len(frame)):
            for j in range(len(frame.columns)):
                value = values[i,j]
                if np.isfinite(value):
                    text = f'{value:.1f}' if percent or abs(value)<10 else f'{value:.0f}'
                    ax.text(j,i,text,ha='center',va='center',fontsize=7,color='white' if value>midpoint and cmap=='YlGnBu' else 'black')
    plt.colorbar(im,ax=ax,fraction=.035,pad=.02)
    return ax

def ci_rank(scope, metric, ax):
    d = hp_stats[hp_stats.is_primary & hp_stats.scope.eq(scope)].set_index('config').reindex(ORDER)
    d = d.sort_values(metric+'_mean',ascending=metric in LOWER_BETTER)
    factor = 100 if metric in PERCENT else 1
    y = np.arange(len(d)); values = d[metric+'_mean']*factor
    ax.scatter(values,y,c=[COLORS[x] for x in d.index],s=30,zorder=3)
    if metric+'_ci95_low' in d:
        lo=d[metric+'_ci95_low']*factor; hi=d[metric+'_ci95_high']*factor
        ax.hlines(y,lo,hi,color='#586878',alpha=.8)
    ax.set_yticks(y,[label(x) for x in d.index]); ax.invert_yaxis()
    ax.set_title(scope); ax.set_xlabel(PRETTY.get(metric,metric)+(' (%)' if metric in PERCENT else ''))
    ax.grid(axis='x',alpha=.2)

def paired_plot(frame, scope, metrics, title, group='scope'):
    d = frame[frame[group].eq(scope)]
    fig, axes = plt.subplots(1,len(metrics),figsize=(5.1*len(metrics),max(4,.5*d[['first','second']].drop_duplicates().shape[0])))
    axes = np.atleast_1d(axes)
    for ax,metric in zip(axes,metrics):
        part=d[d.metric.eq(metric)].copy()
        factor=100 if metric in PERCENT else 1
        y=np.arange(len(part));mean=part.delta_second_minus_first_mean*factor
        lo=part.ci95_low*factor;hi=part.ci95_high*factor
        ax.hlines(y,lo,hi,color='#546579');ax.scatter(mean,y,c='#007f8b',s=25)
        ax.axvline(0,color='#bb5555',ls='--',lw=1)
        ax.set_yticks(y,[label(a)+' → '+label(b) for a,b in zip(part['first'],part['second'])]);ax.invert_yaxis()
        ax.set_xlabel('Second − first'+(' (percentage points)' if metric in PERCENT else ''))
        ax.set_title(PRETTY.get(metric,metric));ax.grid(axis='x',alpha=.15)
    fig.suptitle(title+' | descriptive 95% paired cluster intervals',y=1.02)
    fig.tight_layout();plt.show();plt.close(fig)

def curve_grid(metric, configs=FOCUS, show_ci=False):
    fig,axes=plt.subplots(3,3,figsize=(17,12))
    factor=100 if metric in PERCENT else 1
    for ax,kind in zip(axes.flat,TYPES):
        for config in configs:
            d=syn_stats[syn_stats.config.eq(config)&syn_stats.transformation_type.eq(kind)].sort_values('transformation_strength')
            x=d.transformation_strength.to_numpy();y=d[metric+'_mean'].to_numpy()*factor
            ax.plot(x,y,'o-',ms=3,lw=1.5,label=label(config),color=COLORS[config])
            if show_ci and metric+'_ci95_low' in d:
                ax.fill_between(x,d[metric+'_ci95_low'].to_numpy()*factor,d[metric+'_ci95_high'].to_numpy()*factor,color=COLORS[config],alpha=.08)
            baseline=syn_stats[syn_stats.config.eq(config)&syn_stats.transformation_type.eq('identity')]
            if len(baseline):
                identity_x=1 if kind in ('scale','contrast','gamma') else 0
                ax.scatter([identity_x],[baseline.iloc[0][metric+'_mean']*factor],marker='x',s=30,color=COLORS[config])
        ax.set_title(kind);ax.set_xlabel(TYPE_AXIS[kind]);ax.set_ylabel(PRETTY.get(metric,metric)+(' (%)' if metric in PERCENT else ''))
        if metric in PERCENT:ax.set_ylim(-3,103)
        ax.grid(alpha=.18)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=min(6,len(configs)),bbox_to_anchor=(.5,-.01))
    fig.suptitle('Synthetic: '+PRETTY.get(metric,metric)+' | 8 fixed sources per level; x = shared identity reference',y=1.01)
    fig.tight_layout();plt.show();plt.close(fig)

def primary_scope(scope):
    return hp_stats[hp_stats.is_primary & hp_stats.scope.eq(scope)].copy()

def leaders(frame, metric, max_names=None):
    values=frame[metric+'_mean']
    best=values.min() if metric in LOWER_BETTER else values.max()
    names=[label(c) for c in frame.loc[np.isclose(values,best,atol=1e-10,rtol=1e-10),'config']]
    if max_names and len(names)>max_names:return ', '.join(names[:max_names])+f' … ({len(names)} tied)',best
    return ', '.join(names),best

assert len(ORDER)==17 and set(hp.config)==set(ORDER)
""")

md("""
## 3. 先看问题导向的结论导航

下表由数据即时计算。H accuracy 和 matching score 是不同目标：全图几何准确率最高，不代表特征恢复比例或正确点数也最高。Synthetic 并列很多，完整名单保留在对应热图；下表截短长名单，不制造唯一赢家。
""")
code(r"""
rows=[]
for scope in ('illumination','viewpoint','overall'):
    d=primary_scope(scope)
    for metric in ('accuracy_5px','matching_score','precision','n_correct'):
        names,value=leaders(d,metric)
        rows.append({'场景':scope,'目标':PRETTY.get(metric,metric),'观测最佳配置':names,
                     '观测值':f'{100*value:.2f}%' if metric in PERCENT else f'{value:.1f}', '证据范围':'HPatches；点估计，比较方向看§12'})
for kind in TYPES:
    names,value=leaders(endpoint_stats[endpoint_stats.is_primary & endpoint_stats.transformation_type.eq(kind)],'accuracy_5px',4)
    rows.append({'场景':'Synthetic '+kind,'目标':'H accuracy <=5px at endpoints','观测最佳配置':names,
                 '观测值':f'{100*value:.2f}%','证据范围':'16 pairs / 8 fixed sources；完整并列见§13'})
scenario_leaders=pd.DataFrame(rows)
table(scenario_leaders)
note('**已有证据的主线：**光照与视角需要分别选型；旋转/尺度会改变学习配置与经典配置的取舍；后文用配对比较、失败分母和阶段成本检验这些点估计。')
""")

md("""
## 4. 检测行为：数量、重复性与描述子过滤

检测器数量和稳定性单独评价。下图将 descriptor 前、后的 repeatability 放在一起；同一特征上的多个 matcher 不会改变 repeatability。主实验 cap=2048，检测数量不是天然不受约束的算法能力；自写 FAST 参数实验采用不同范围，见§22。
""")
code(r"""
fig,axes=plt.subplots(1,2,figsize=(14,8))
for ax,scope in zip(axes,('illumination','viewpoint')):
    d=primary_scope(scope).set_index('config').reindex(ORDER)
    heatmap(d[['detector_repeatability_mean','feature_repeatability_mean','pmr_mean','matching_score_mean']]
        .rename(columns=lambda c:c.replace('_mean','')),scope+': repeatability vs matching (%)',ax,percent=True,vmin=0,vmax=100)
fig.tight_layout();plt.show();plt.close(fig)
detector_columns=['config','detected_keypoints_image1','detected_keypoints_image2','detected_before_limit_image1','features_image1_total','features_image2_total']
table(hp[detector_columns].groupby('config',sort=False).mean().reindex(ORDER).reset_index())
note('**可以推断：**检测得多、检测重复性高，并不足以单独解释 matching score 或 H accuracy。FAST 的三种描述子还可能删除不同的边界点；SP / RootSIFT 的 cap 前点数未记录时保持缺失。')
""")

md("""
## 5. 四项必需匹配指标与可复现分母

全部 17 配置、两个类别都展示 PMR / Precision / Recall / Matching score。下表同时保留评价区点数、putative/correct/GT correspondences 的 pair 均值与有效样本数；这些均值不是将总计数相除所得。
""")
code(r"""
fig,axes=plt.subplots(1,2,figsize=(15,8))
for ax,scope in zip(axes,('illumination','viewpoint')):
    d=primary_scope(scope).set_index('config').reindex(ORDER)
    heatmap(d[['pmr_mean','precision_mean','matching_score_mean','recall_mean']].rename(columns=lambda c:c.replace('_mean','')),
            scope+': required matching metrics (%)',ax,percent=True,vmin=0,vmax=100)
fig.tight_layout();plt.show();plt.close(fig)
cols=['config','scope','pair_count','n_features_mean','n_putative_mean','n_correct_mean','n_correspondences_mean',
      'pmr_valid_count','precision_valid_count','matching_score_valid_count','recall_valid_count']
table(hp_stats[hp_stats.is_primary & hp_stats.scope.isin(['illumination','viewpoint'])][cols])
note('**解释：**Ratio 通常提高 precision，但会舍弃一部分可恢复的对应；CC 的正确点数/recall 往往更高。不同 detector 的 recall 分母不同，因此跨特征配置时同时看 correct 数量和 matching score。')
""")

md("""
## 6. 单应性：光照、视角和几何精度阈值

图一是 95% sequence-cluster 区间。图二从**已经保存的 H error**计算不同评价阈值下的命中率，失败始终进入分母；它是评价阈值敏感性，**不是重新改变 RANSAC 阈值**。
""")
code(r"""
fig,axes=plt.subplots(1,2,figsize=(14,8))
for ax,scope in zip(axes,('illumination','viewpoint')):ci_rank(scope,'accuracy_5px',ax)
fig.tight_layout();plt.show();plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(14,4.5))
thresholds=np.linspace(.25,10,80)
for ax,scope in zip(axes,('illumination','viewpoint')):
    for config in FOCUS+['sift_lightglue/lightglue']:
        g=hp[hp.category.eq(scope)&hp.config.eq(config)]
        hit=[100*(g.homography_success & g.homography_error_px.le(t)).mean() for t in thresholds]
        ax.plot(thresholds,hit,label=label(config),color=COLORS[config])
    for t in (3,5):ax.axvline(t,color='grey',alpha=.4,ls=':')
    ax.set(xlabel='Evaluation corner error threshold (px)',ylabel='Fraction of ALL pairs (%)',title=scope,ylim=(0,102));ax.grid(alpha=.2)
axes[1].legend(loc='lower right');fig.tight_layout();plt.show();plt.close(fig)
v=primary_scope('viewpoint').set_index('config');i=primary_scope('illumination').set_index('config')
delta=(v.accuracy_5px_mean-i.accuracy_5px_mean).sort_values()*100
note(f'**观测：**所有配置的视角/光照差都直接在上图可见；最明显的视角相对下降为 {label(delta.index[0])}：{delta.iloc[0]:+.2f} 个百分点。比较阈值改变时，配置的排序也可能改变，不能只选一个有利阈值。')
""")

md("""
## 7. 失败、长尾误差与均值为何可能误导

`homography_success=True` 只说明估计器返回有限、非退化 H 和至少四个内点。必须同时看 GT accuracy。图中误差分位数只使用有限结果；失败数量单独列出。极大有限误差保留，没有删除或裁剪后重排。
""")
code(r"""
d=primary_scope('overall').set_index('config').reindex(ORDER)
fig,axes=plt.subplots(1,3,figsize=(19,8))
heatmap(d[['homography_success_mean','accuracy_3px_mean','accuracy_5px_mean']].rename(columns=lambda x:x.replace('_mean','')),
        'Returned H vs GT accuracy (%)',axes[0],percent=True,vmin=0,vmax=100)
y=np.arange(len(d))
for metric,marker in [('homography_error_px_mean','o'),('homography_error_px_median','s'),('homography_error_p95_px','^')]:
    axes[1].scatter(d[metric],y,label=metric.replace('homography_error_',''),marker=marker,s=25)
axes[1].set_xscale('log');axes[1].set_yticks(y,[label(c) for c in d.index]);axes[1].set_title('Finite H errors: mean / median / P95');axes[1].set_xlabel('Corner error (px), log axis');axes[1].legend()
axes[2].barh(y,d.error_top1pct_sum_share*100,color='#cf8150');axes[2].set_yticks(y,[label(c) for c in d.index]);axes[2].set_xlabel('Share of total finite error in worst 1% (%)');axes[2].set_title('Tail concentration')
fig.tight_layout();plt.show();plt.close(fig)
table(d.reset_index()[['config','pair_count','failure_count','invalid_error_count','homography_error_px_valid_count',
 'homography_error_px_mean','homography_error_px_median','homography_error_p95_px','homography_error_p100_px','error_top1pct_sum_share']])
failure_reasons=raw[raw.is_primary & ~raw.homography_success].groupby(['dataset','config','homography_failure_reason']).size().rename('failed_pairs').reset_index()
table(failure_reasons)
table(hp.nlargest(10,'homography_error_px')[['config','sequence','pair','homography_error_px','n_correct','ransac_inliers','ransac_reprojection_error_px']])
worst=d.error_top1pct_sum_share.idxmax()
note(f'**结论：**{label(worst)} 的最大约 1% 有限误差贡献 {100*d.loc[worst,"error_top1pct_sum_share"]:.1f}% 的误差总和。只比较平均误差容易被少数灾难性估计控制；“返回 H”也不能替代全 pair 的阈值准确率。')
""")

md("""
## 8. 正确匹配、RANSAC 内点与局部 residual

GT 正确性和 RANSAC 内点属于不同判断。RANSAC 使用 raw matches；评价区 `n_putative` 不等于 raw match 数量。低内点 residual 并不保证四个角点的全图 GT transfer error 低。
""")
code(r"""
fig,axes=plt.subplots(1,3,figsize=(16,4.5))
for ax,config in zip(axes,['sift/bf_crosscheck','orb/bf_crosscheck','superpoint_lightglue/lightglue']):
    d=hp[hp.config.eq(config)&hp.category.eq('viewpoint')]
    finite=d.ransac_reprojection_error_px.gt(0)&d.homography_error_px.gt(0)
    ax.scatter(d.loc[finite,'ransac_reprojection_error_px'],d.loc[finite,'homography_error_px'],s=10,alpha=.45,color=COLORS[config])
    ax.set_xscale('log');ax.set_yscale('log');ax.axhline(5,color='#aa5555',ls='--')
    ax.set(xlabel='RANSAC inlier residual (px)',ylabel='GT corner error (px)',title=label(config)+' | viewpoint');ax.grid(alpha=.15)
fig.tight_layout();plt.show();plt.close(fig)
table(primary_scope('viewpoint')[['config','n_correct_mean','ransac_inliers_mean','ransac_inlier_ratio_mean',
 'ransac_reprojection_error_px_mean','ransac_reprojection_error_px_valid_count','accuracy_5px_mean','failure_count']])
note('**解释：**内点由该方法自己的估计筛选，局部 residual 可能很小而角点外推误差很大；空间覆盖与非共线性也会影响 H，但当前 CSV 没有保存对应点的完整空间分布，所以这里不能作因果证明。')
""")

md("""
## 9. 序列差异、目标帧难度与最困难样本

下面保留序列层面的变化，不把 580 pairs 当成 580 个独立场景。目标编号不是跨序列通用的变化强度，但可检查同序列第一帧到后续帧的观测趋势。
""")
code(r"""
fig,axes=plt.subplots(2,1,figsize=(21,11))
for ax,scope in zip(axes,('illumination','viewpoint')):
    m=hp[hp.category.eq(scope)].pivot_table(index='config',columns='sequence',values='accuracy_5px',aggfunc='mean').reindex(ORDER)
    heatmap(m,scope+': H<=5px per sequence (5 target pairs)',ax,percent=True,vmin=0,vmax=100,annotate=False)
    ax.tick_params(axis='x',labelsize=6)
fig.tight_layout();plt.show();plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(14,4.5))
for ax,scope in zip(axes,('illumination','viewpoint')):
    for config in FOCUS:
        s=hp[hp.category.eq(scope)&hp.config.eq(config)].groupby('target_index').accuracy_5px.mean()*100
        ax.plot(s.index,s.values,'o-',label=label(config),color=COLORS[config])
    ax.set(title=scope,xlabel='Target image index',ylabel='H<=5px (% of ALL pairs)',xticks=[2,3,4,5,6]);ax.grid(alpha=.2)
axes[1].legend();fig.tight_layout();plt.show();plt.close(fig)
hard_sequences=hp.groupby(['category','sequence']).agg(mean_accuracy=('accuracy_5px','mean'), mean_correct=('n_correct','mean'), failed_estimates=('failure_rate','sum')).sort_values('mean_accuracy')
display(hard_sequences.head(12))
note('上述困难序列是这份固定数据中的探索性诊断，排序平均了 17 配置；不能将它解释为经过独立标注的通用场景难度，也不用于重新挑选测试样本。')
""")

md("""
## 10. BF Ratio vs Cross-check：同特征、同 pair 的取舍

差值方向为 **CC − Ratio**；accuracy/precision 为百分点，正确点为数量，时间为 ms。图中跨零的区间表示方向证据不足。两策略共享特征哈希和 extraction IDs，提取时间相同。
""")
code(r"""
for scope in ('illumination','viewpoint'):
    paired_plot(bf_pairs,scope,['accuracy_5px','precision','n_correct','matching_ms'],'BF: '+scope)
table(bf_pairs[bf_pairs.scope.eq('viewpoint') & bf_pairs.metric.isin(['accuracy_5px','precision','matching_ms'])]
      [['first','second','metric','delta_second_minus_first_mean','ci95_low','ci95_high','paired_valid_count']])
d=bf_pairs[bf_pairs.scope.eq('viewpoint')&bf_pairs.metric.eq('accuracy_5px')]
supported=d[d.ci95_low.gt(0)]
note('**视角 5px 方向得到当前配对区间支持的 CC 优势：**'+(', '.join(label(c) for c in supported['second']) or '无')+
     '。这不代表光照下同样胜出；更高 precision、更高正确点数和更低时间也不是同一个目标。')
""")

md("""
## 11. 学习匹配器：共享 SuperPoint / RootSIFT 的受控比较

原 SIFT baseline 与 RootSIFT+LG 的提取阈值、octaves、归一化不同，不能归因成纯 matcher 改进。RootSIFT 两个 BF controls 才能隔离 LG；SuperPoint 四分支则严格共享同一特征。CPU BF 和 CUDA LG/SG 的时间是本地部署成本，不是同设备纯算法加速。
""")
code(r"""
shared=[]
for dataset in ('hpatches','synthetic','graf'):
    for family in ('superpoint','sift_compatible'):
        d=raw[raw.dataset.eq(dataset)&raw.detector.eq(family)]
        fields=['feature_sha256_image1','feature_sha256_image2','extraction_id_image1','extraction_id_image2']
        bad=d.groupby('pair')[fields].nunique().gt(1).any(axis=1)
        assert not bad.any()
        shared.append({'dataset':dataset,'feature_family':family,'pairs_checked':len(bad),'mismatches':int(bad.sum())})
display(pd.DataFrame(shared))
for scope in ('illumination','viewpoint'):
    paired_plot(learned_pairs,scope,['accuracy_5px','n_correct','matching_ms'],'Controlled matchers: '+scope)
table(learned_pairs[learned_pairs.scope.eq('viewpoint')&learned_pairs.metric.isin(['accuracy_5px','recall','matching_ms'])]
 [['first','second','metric','first_paired_mean','second_paired_mean','delta_second_minus_first_mean','ci95_low','ci95_high','paired_valid_count','matcher_only']])
note('**结论边界：**LG/SG 增加可恢复对应的证据与改善角点几何的证据要分开看；不能由 recall 提高直接推出 H 更准，也不能由 SG 点估计略高宣布其普遍胜过 LG。')
""")

md("""
## 12. 全部配置两两比较：哪些优势的方向比较明确？

矩阵单元是 **行配置 − 列配置** 的 5px accuracy 差（百分点），红色为正。黑点表示该 pair 的 95% 配对区间完全高于零；这是描述性方向证据，未经多重比较校正，不能称为全面显著支配。比较完整 pipeline 时，不把差异归因于 matcher 单一因素。
""")
code(r"""
fig,axes=plt.subplots(1,2,figsize=(19,8))
for ax,scope in zip(axes,('illumination','viewpoint')):
    values=pd.DataFrame(0.,index=ORDER,columns=ORDER);support=pd.DataFrame(False,index=ORDER,columns=ORDER)
    d=pipeline_pairs[pipeline_pairs.scope.eq(scope)&pipeline_pairs.metric.eq('accuracy_5px')]
    for row in d.itertuples():
        values.loc[row.second,row.first]=100*row.delta_second_minus_first_mean
        values.loc[row.first,row.second]=-100*row.delta_second_minus_first_mean
        support.loc[row.second,row.first]=row.ci95_low>0
        support.loc[row.first,row.second]=row.ci95_high<0
    heatmap(values,scope+': row − column accuracy (pp)',ax,cmap='RdBu_r',vmin=-35,vmax=35,annotate=False)
    ys,xs=np.where(support.to_numpy());ax.scatter(xs,ys,s=10,c='black')
    ax.tick_params(axis='x',labelsize=7)
fig.tight_layout();plt.show();plt.close(fig)
note('重叠的单方法区间不能替代配对区间；矩阵也没有保证某个配置在每个 pair 都优于另一配置。需要具体比较时，§24 可显示精确差值、区间和共同有效分母。')
""")

md("""
## 13. Synthetic 极值条件：全部 17 配置的场景能力

各类型独立分析：rotation ±90°；scale .5/2；translation ±.25W/H；shear ±.25；perspective ±.12；brightness ±60；contrast .6/1.4；gamma .6/1.6。每格 16 pairs、8 个 source clusters。

accuracy、matching score 和检测重复性是不同维度。100% 命中只说明这八张固定源图的观测，不保证总体可靠；不同类型的参数不能合成一条共同“强度”轴。
""")
code(r"""
for metric in ('accuracy_5px','matching_score','detector_repeatability'):
    d=endpoint_stats[endpoint_stats.is_primary].pivot(index='config',columns='transformation_type',values=metric+'_mean').reindex(index=ORDER,columns=TYPES)
    heatmap(d,'Synthetic endpoints: '+PRETTY.get(metric,metric)+' (%)',percent=True,vmin=0,vmax=100)
    plt.tight_layout();plt.show();plt.close()
summary=[]
for kind in TYPES:
    d=endpoint_stats[endpoint_stats.is_primary&endpoint_stats.transformation_type.eq(kind)]
    best_score,score=leaders(d,'matching_score',3)
    best_h,acc=leaders(d,'accuracy_5px',3)
    summary.append({'type':kind,'parameters':d.endpoint_parameters.iloc[0],'best H accuracy':best_h,'H accuracy %':100*acc,
                    'best matching score':best_score,'score %':100*score})
table(pd.DataFrame(summary))
note('**可解释的现象：**旋转/尺度的排序与 HPatches viewpoint 不同；SIFT、ORB、BRIEF、带方向机制的 BRISK/FREAK 和学习配置表现不能用“经典/学习”两个标签概括。机制解释是结合实现作出的假设，未通过训练消融或完整空间分布数据作因果验证。')
""")

md("""
## 14. 全参数曲线：变化是否单调？

默认展示六个有不同角色的配置，全部 17 配置已在热图中覆盖，并可在§24自由选择。每个点是八个 source 的宏平均。叉号仅引用唯一 identity 测量，不增加样本。

依次看 H accuracy、matching score、precision、recall、detector repeatability 和可评价特征数，避免只依据某一条曲线下结论。参数正负、插值、裁剪和点保留会共同变化，因此曲线不必随名义强度单调。
""")
for metric in ('accuracy_5px','matching_score','precision','recall','detector_repeatability','n_features'):
    code(f"curve_grid('{metric}')")

md("""
## 15. 同一特征上的学习 matcher：旋转/尺度是否带来不同结论？

下图和 paired endpoint 区间只讨论共享提取器的匹配器替换。SG 的成本更高，是否值得需要结合场景；不能从 HPatches 的一个总体平均预测 ±90° 的表现。
""")
code(r"""
configs=['superpoint/bf_ratio','superpoint/bf_crosscheck','superpoint_lightglue/lightglue','superpoint_superglue/superglue']
fig,axes=plt.subplots(1,3,figsize=(16,4.5))
for ax,kind in zip(axes,('rotation','scale','perspective')):
    for config in configs:
        d=syn_stats[syn_stats.config.eq(config)&syn_stats.transformation_type.eq(kind)].sort_values('transformation_strength')
        ax.plot(d.transformation_strength,100*d.accuracy_5px_mean,'o-',label=label(config),color=COLORS[config])
    ax.set(title=kind,xlabel=TYPE_AXIS[kind],ylabel='H<=5px (%)',ylim=(-3,103));ax.grid(alpha=.2)
axes[2].legend();fig.tight_layout();plt.show();plt.close(fig)
for kind in ('rotation','scale'):
    d=syn_pairs[syn_pairs.matcher_only & syn_pairs.transformation_type.eq(kind)]
    paired_plot(d,kind,['accuracy_5px','n_correct'],kind+' endpoint controls',group='transformation_type')
note('相同 SuperPoint 上 matcher 的变化不能改变 detector repeatability。较高 recall / correct 但较低 H accuracy 的组合说明：可靠点数之外，全图几何仍需单独评价。')
""")

md("""
## 16. 正负方向与缩小/放大的不对称

分别比较两端参数，不把 ± 参数自动视为等难，也不把 scale .5 与 2 的 crop/可见内容视为相同。下图是点估计差，不提供新的显著性结论；gamma .6/1.6 不是互为倒数。
""")
code(r"""
asym=[]
for kind in TYPES:
    d=syn_stats[syn_stats.is_primary&syn_stats.transformation_type.eq(kind)]
    left,right=d.transformation_strength.min(),d.transformation_strength.max()
    a=d[d.transformation_strength.eq(left)].set_index('config');b=d[d.transformation_strength.eq(right)].set_index('config')
    for config in ORDER:
        asym.append({'config':config,'type':kind,'left':left,'right':right,
                     'accuracy difference':100*(b.loc[config,'accuracy_5px_mean']-a.loc[config,'accuracy_5px_mean']),
                     'score difference':100*(b.loc[config,'matching_score_mean']-a.loc[config,'matching_score_mean'])})
asym=pd.DataFrame(asym)
heatmap(asym.pivot(index='config',columns='type',values='score difference').reindex(index=ORDER,columns=TYPES),
        'Right endpoint − left endpoint matching score (pp)',cmap='RdBu_r',vmin=-35,vmax=35)
plt.tight_layout();plt.show();plt.close()
table(asym[asym.config.isin(FOCUS)][['config','type','left','right','accuracy difference','score difference']])
""")

md("""
## 17. 光度变化、clip/saturation 与 mask/overlap

亮度是加法、contrast 围绕 127.5 缩放、gamma 是直接指数。clip 比例与最终 0/255 饱和比例不同。几何变换固定画布，48px/特征大小支持过滤在 cap 后执行，不补点；高评价区 score 不等于全图覆盖率。

这里展示共变关系，不将它称为已经证明的退化原因。模型 padding/scale-space/top-k 影响不能由有限 support mask 完全消除。
""")
code(r"""
reference='superpoint_lightglue/lightglue'
fig,axes=plt.subplots(2,3,figsize=(16,8))
for ax,kind in zip(axes[0],('brightness','contrast','gamma')):
    d=syn_stats[syn_stats.config.eq(reference)&syn_stats.transformation_type.eq(kind)].sort_values('transformation_strength')
    for metric,style in [('photometric_clipped_fraction','o-'),('photometric_saturated_fraction','s-'),('matching_score','^-')]:
        ax.plot(d.transformation_strength,100*d[metric+'_mean'],style,label=metric)
    ax.set(title=kind,xlabel=TYPE_AXIS[kind],ylabel='Pixel / feature fraction (%)');ax.grid(alpha=.2)
axes[0,2].legend(fontsize=7)
for ax,kind in zip(axes[1],('rotation','scale','translation_x')):
    d=syn_stats[syn_stats.config.eq(reference)&syn_stats.transformation_type.eq(kind)].sort_values('transformation_strength')
    for metric in ('overlap_ratio','support_overlap_ratio','retained_fraction_image2'):
        ax.plot(d.transformation_strength,100*d[metric+'_mean'],'o-',label=metric)
    ax.set(title=kind,xlabel=TYPE_AXIS[kind],ylabel='Content / retained fraction (%)');ax.grid(alpha=.2)
axes[1,2].legend(fontsize=7);fig.suptitle('SP+LG: photometric and visibility context');fig.tight_layout();plt.show();plt.close(fig)
maskcols=['config','transformation_type','transformation_strength','overlap_ratio_mean','support_overlap_ratio_mean',
 'target_valid_ratio_mean','retained_fraction_image1_mean','retained_fraction_image2_mean','n_features_mean']
table(syn_stats[syn_stats.config.isin(FOCUS)&syn_stats.transformation_type.eq('scale')&syn_stats.transformation_strength.isin([.5,2])][maskcols])
note('缩小和放大对应不同的可见内容与保留比例；角点误差还会把局部估计外推到不可见角落。因此这些曲线是固定画布协议下的综合结果，不能解释成纯粹、不受裁剪影响的 invariance。')
""")

md("""
## 18. 八张源图的不确定性：CI、leave-one-source-out 和源图差异

区间描述固定八图的敏感性，不能代表广泛自然场景总体。bootstrap 的 [100%,100%] 只反映观测中全成功。LOO 每次删除整张 source，而不是某个 level；同一来源的两个端点保持依赖。
""")
code(r"""
fig,axes=plt.subplots(1,2,figsize=(15,8))
for ax,kind in zip(axes,('rotation','scale')):
    d=endpoint_stats[endpoint_stats.is_primary&endpoint_stats.transformation_type.eq(kind)].set_index('config').reindex(ORDER)
    y=np.arange(len(d))
    ax.hlines(y,100*d.accuracy_5px_ci95_low,100*d.accuracy_5px_ci95_high,color='#65788a',lw=2,label='95% source-cluster CI')
    ax.scatter(100*d.accuracy_5px_mean,y,c=[COLORS[c] for c in d.index],s=28)
    ax.hlines(y+.15,100*d.accuracy_5px_leave_one_cluster_out_min,100*d.accuracy_5px_leave_one_cluster_out_max,color='#e69a40',lw=2,label='Leave one source out')
    ax.set_yticks(y,[label(c) for c in d.index]);ax.invert_yaxis();ax.set(title=kind+' endpoints',xlabel='H<=5px (% of ALL endpoint pairs)',xlim=(-3,103));ax.legend(fontsize=8)
fig.tight_layout();plt.show();plt.close(fig)
print('Source endpoint columns:',list(source_endpoints.columns[:10]))
fig,axes=plt.subplots(1,2,figsize=(16,8))
for ax,kind in zip(axes,('rotation','scale')):
    d=source_endpoints[source_endpoints.transformation_type.eq(kind)&source_endpoints.config.isin(ORDER)].copy()
    source_col='source_image' if 'source_image' in d else 'source'
    d[source_col]=d[source_col].map(lambda p:Path(p).parent.name)
    value_col='accuracy_5px_mean' if 'accuracy_5px_mean' in d else 'accuracy_5px'
    m=d.pivot(index='config',columns=source_col,values=value_col).reindex(ORDER)
    heatmap(m,kind+': per-source endpoint accuracy (%)',ax,percent=True,vmin=0,vmax=100)
fig.tight_layout();plt.show();plt.close(fig)
""")

md("""
## 19. 运行成本：检测、描述、联合提取、匹配与缓存复用

经典配置为 CPU；SP 提取在 CUDA，SP+BF 在 CPU 匹配；RootSIFT 提取 CPU、LG 匹配 CUDA。BF 计时包含 matcher 创建/整理，学习 matcher 计时以 forward 为主，因此不能推出同设备算法加速。

两图阶段和是单 pair 的成本估计，不意味着缓存 reference 被重复提取。下面显式检查 unique extraction IDs，并用唯一测量观察提取时间分布。
""")
code(r"""
d=primary_scope('overall').set_index('config').reindex(ORDER)
stage=pd.DataFrame(index=ORDER)
stage['Detection']=d.detection_ms_image1_mean+d.detection_ms_image2_mean
stage['Description']=d.description_ms_image1_mean+d.description_ms_image2_mean
stage['Joint extraction']=d.joint_extraction_ms_image1_mean+d.joint_extraction_ms_image2_mean
stage['Matching']=d.matching_ms_mean
fig,axes=plt.subplots(1,2,figsize=(17,8))
left=np.zeros(len(stage));y=np.arange(len(stage))
for name,color in zip(stage,['#418eaa','#91baca','#b697c5','#e09750']):
    values=stage[name].fillna(0).to_numpy() # 仅堆叠绘图：不适用阶段无段，原始 NaN 不改变。
    axes[0].barh(y,values,left=left,label=name,color=color);left+=values
axes[0].set_yticks(y,[label(c) for c in ORDER]);axes[0].set_xlabel('Mean pair stages (ms; additive linear axis)');axes[0].legend();axes[0].set_title('Stage contributions')
axes[1].barh(y,d.pair_stage_total_ms_mean,color=[COLORS[c] for c in ORDER]);axes[1].set_xscale('log');axes[1].set_yticks(y,[label(c) for c in ORDER]);axes[1].set_xlabel('Mean pair stages (ms; log axis)');axes[1].set_title('Total extraction + matching cost')
fig.tight_layout();plt.show();plt.close(fig)
devices=hp[['config','extraction_device','matching_device']].drop_duplicates()
table(stage.join(d[['pair_stage_total_ms_mean','matching_ms_valid_count']]).reset_index().rename(columns={'index':'config'}).merge(devices,on='config'))
unique_parts=[]
for i in (1,2):
    p=hp[['extraction_id_image'+str(i),'feature_source','extraction_device',f'detection_ms_image{i}',f'description_ms_image{i}',f'joint_extraction_ms_image{i}']].copy()
    p.columns=['extraction_id','feature_source','device','detection_ms','description_ms','joint_extraction_ms'];unique_parts.append(p)
refs=pd.concat(unique_parts,ignore_index=True)
unique=refs.drop_duplicates('extraction_id').copy()
unique['extraction_ms']=unique[['detection_ms','description_ms']].sum(axis=1,min_count=2).combine_first(unique.joint_extraction_ms)
reuse=refs.groupby('feature_source').size().rename('referenced_row_sides').to_frame().join(unique.groupby('feature_source').size().rename('unique_extractions'))
display(reuse)
fig,ax=plt.subplots(figsize=(11,5))
families=sorted(unique.feature_source.unique())
ax.boxplot([unique[unique.feature_source.eq(f)].extraction_ms.dropna().to_numpy() for f in families],tick_labels=families,showfliers=False)
ax.set_yscale('log');ax.set_ylabel('Unique image extraction time (ms; log)');ax.set_title('Each extraction identity counted once');ax.tick_params(axis='x',rotation=25)
fig.tight_layout();plt.show();plt.close(fig)
note('箱图隐藏散点只为显示分布主体，没有删除数据或改变统计。真实 end-to-end 帧率、冷启动和峰值显存未测，不能由上述数字保证某配置满足实时系统预算。')
""")

md("""
## 20. 描述子尺寸与内存

ORB/BRIEF 的 32 uint8 维是 **256 bits / 32 bytes**；BRISK/FREAK 的 64 uint8 维是 512 bits。SIFT 是 128 float32=512 bytes，KAZE 是 64 float32=256 bytes，SP 是 256 float32=1024 bytes。图只比较 descriptor payload，不代表算法或 GPU 总内存。
""")
code(r"""
schema=hp.groupby('config',sort=False).agg(descriptor_dim=('descriptor_dim','first'),dtype=('descriptor_dtype','first'),
 bytes_per_descriptor=('bytes_per_descriptor','first'),mean_pair_mib=('descriptor_pair_mib','mean'),p95_pair_mib=('descriptor_pair_mib',lambda x:x.quantile(.95))).reindex(ORDER)
schema['binary_bits']=np.where(schema.dtype.eq('uint8'),schema.bytes_per_descriptor*8,np.nan)
table(schema.reset_index())
fig,axes=plt.subplots(1,2,figsize=(14,7));y=np.arange(len(schema))
for ax,col,title in zip(axes,('bytes_per_descriptor','mean_pair_mib'),('Bytes per descriptor','Mean pair descriptor payload (MiB)')):
    ax.barh(y,schema[col],color=[COLORS[c] for c in schema.index]);ax.set_yticks(y,[label(c) for c in schema.index]);ax.set_title(title);ax.grid(axis='x',alpha=.2)
fig.tight_layout();plt.show();plt.close(fig)
""")

md("""
## 21. 准确率—效率 Pareto 与预算下的候选

分别展示本地异构部署和完全 CPU 的前沿。Pareto 只使用当前 accuracy/time 点估计：一个配置可能在视角/时间二维被支配，却在旋转、尺度、内存或失败率上有独特价值。没有自定义加权总分。
""")
code(r"""
def pareto_flags(d,x='pair_stage_total_ms_mean',y='accuracy_5px_mean'):
    a=d[[x,y]].to_numpy(float);keep=np.ones(len(a),bool)
    for j in range(len(a)):
        better=(a[:,0]<=a[j,0])&(a[:,1]>=a[j,1])&((a[:,0]<a[j,0])|(a[:,1]>a[j,1]))
        keep[j]=not better.any()
    return keep

v=primary_scope('viewpoint').merge(devices,on='config')
fig,axes=plt.subplots(1,2,figsize=(17,6))
for ax,cpu_only in zip(axes,(False,True)):
    d=v[v.extraction_device.eq('cpu')&v.matching_device.eq('cpu')].copy() if cpu_only else v.copy()
    flags=pareto_flags(d)
    for row,front in zip(d.itertuples(),flags):
        ax.scatter(row.pair_stage_total_ms_mean,100*row.accuracy_5px_mean,s=85 if front else 23,
                   marker='s' if row.matching_device=='cuda' else 'o',color=COLORS[row.config],edgecolor='black' if front else 'none')
        ax.annotate(label(row.config),(row.pair_stage_total_ms_mean,100*row.accuracy_5px_mean),xytext=(3,4),textcoords='offset points',fontsize=7)
    frontier=d.loc[flags].sort_values('pair_stage_total_ms_mean');ax.plot(frontier.pair_stage_total_ms_mean,100*frontier.accuracy_5px_mean,ls='--',color='grey',alpha=.5)
    ax.set_xscale('log');ax.set(title='All-CPU only' if cpu_only else 'Local mixed CPU / CUDA deployment',xlabel='Pair stage time (ms; log)',ylabel='Viewpoint H<=5px (%)');ax.grid(alpha=.15)
fig.tight_layout();plt.show();plt.close(fig)
budget_rows=[]
for scope in ('illumination','viewpoint'):
    d=primary_scope(scope).merge(devices,on='config')
    for cpu_only in (False,True):
        for budget in (30,50,100,250,800,1500):
            candidates=d[d.pair_stage_total_ms_mean.le(budget)]
            if cpu_only:candidates=candidates[candidates.extraction_device.eq('cpu')&candidates.matching_device.eq('cpu')]
            if candidates.empty:
                names='无可行配置';acc=np.nan
            else:names,acc=leaders(candidates,'accuracy_5px',3)
            budget_rows.append({'scope':scope,'deployment':'all CPU' if cpu_only else 'local mixed','stage budget ms':budget,
                                'point-best feasible configs':names,'H<=5px %':100*acc})
table(pd.DataFrame(budget_rows))
note('预算表依据平均阶段时间筛选，不保证每个 pair 都不超时。对于明确需要大旋转/尺度的应用，还应查§13；对 matcher 的作用应查§11，而不是直接从 Pareto 推导因果结论。')
""")

md("""
## 22. FAST 参数与自写 BRIEF：把补充实验按类别展开

FAST：threshold=10/20/40，NMS 两档，与 uncapped SIFT 比较；只覆盖 GRAF 两对和两个 HPatches 序列的十对。BRIEF：固定 seed、256 bits、31×31 patch，uniform/Gaussian 两种采样；是教学实现，不是 OpenCV BRIEF 的逐位复现，也没有方向/尺度归一化。

样本很小，下图描述这份小集，不据此重调正式配置。按类别展示避免把光照与视角混为一个结论。
""")
code(r"""
for name in ('fast_parameters.csv','brief_sampling.csv'):
    remember(RESULTS/'supplementary'/name)
fast=pd.read_csv(RESULTS/'supplementary/fast_parameters.csv')
brief=pd.read_csv(RESULTS/'supplementary/brief_sampling.csv')
assert (len(fast),len(brief),fast.pair.nunique(),brief.pair.nunique())==(84,24,12,12)
fast['setting']=fast.apply(lambda r:'SIFT' if r.method=='sift' else f'FAST t={r.threshold:g} NMS={r.nonmax}',axis=1)
fast_groups=fast.groupby(['dataset','category','setting'],dropna=False).agg(pairs=('pair','size'),keypoints=('keypoints1','mean'),repeatability=('repeatability','mean'),detection_ms=('detection_ms_image1','mean')).reset_index()
table(fast_groups)
fig,axes=plt.subplots(2,3,figsize=(16,9))
settings=['SIFT']+sorted(s for s in fast.setting.unique() if s!='SIFT')
for row,scope in zip(axes,('illumination','viewpoint')):
    d=fast_groups[fast_groups.dataset.eq('hpatches')&fast_groups.category.eq(scope)].set_index('setting').reindex(settings)
    for ax,metric in zip(row,('keypoints','repeatability','detection_ms')):
        ax.bar(range(len(d)),d[metric]*(100 if metric=='repeatability' else 1),color='#538fa2')
        ax.set_xticks(range(len(d)),d.index,rotation=55,ha='right');ax.set_title(scope+' | '+metric)
        if metric=='detection_ms':ax.set_yscale('log')
fig.tight_layout();plt.show();plt.close(fig)
brief_groups=brief.groupby(['dataset','category','strategy']).agg(pairs=('pair','size'),precision=('precision','mean'),recall=('recall','mean'),pmr=('pmr','mean'),matching_score=('matching_score','mean'),description_ms=('description_ms_image1','mean'),matching_ms=('matching_ms','mean')).reset_index()
table(brief_groups)
fig,axes=plt.subplots(1,3,figsize=(15,4.5))
for ax,(dataset,scope) in zip(axes,[('hpatches','illumination'),('hpatches','viewpoint'),('graf','viewpoint')]):
    d=brief[(brief.dataset==dataset)&(brief.category==scope)].pivot(index='pair',columns='strategy',values='matching_score')
    for pair,row in d.iterrows():ax.plot([0,1],100*row[['uniform','gaussian']],'o-',color='grey',alpha=.45)
    ax.plot([0,1],100*d[['uniform','gaussian']].mean(),'o-',color='#ca6f43',lw=3,label='Pair mean')
    ax.set(xticks=[0,1],xticklabels=['uniform','gaussian'],ylabel='Matching score (%)',title=dataset+' / '+scope);ax.grid(alpha=.15)
fig.tight_layout();plt.show();plt.close(fig)
b=brief.groupby('strategy').matching_score.mean()
note(f'**观测：**总体 Gaussian−uniform matching score 为 {100*(b["gaussian"]-b["uniform"]):+.3f} 个百分点；上图同时显示逐 pair 差异，不能因此宣布 Gaussian 在每种场景或更广泛总体上都更优。FAST 检测速度也不能替代整个 detector/descriptor/matcher pipeline 的速度。')
""")

md("""
## 23. GRAF 和实际可视化：关键点、正确/错误匹配、内点

读取已保存的 PNG，不重新处理图像。展示相同 GRAF pair 的多个配置；定量评价使用完整 match 集，图片最多显示 100 条、按距离/置信度排序，因此图片不代表无偏抽样。GT-correct 与 RANSAC inlier 标签分开。

GRAF 只有两个 pairs、一个 sequence，无可用总体 CI；它是几何/定性示例，不能据此决定通用赢家。
""")
code(r"""
def qualitative_path(config,pair,kind):
    method,strategy=config.split('/')
    route={'bf_ratio':('ratio','ratio'),'bf_crosscheck':('crosscheck','crosscheck'),
           'lightglue':('lightglue','lightglue'),'superglue':('superglue','superglue')}[strategy]
    return RESULTS/route[0]/'graf/figures'/method/route[1]/pair/(kind+'.png')

keypoint_configs=[f'{m}/bf_ratio' for m in ('sift','orb','kaze','fast_brief','fast_brisk','fast_freak','superpoint')]+[
 'sift_lightglue/lightglue','superpoint_lightglue/lightglue','superpoint_superglue/superglue']
fig,axes=plt.subplots(5,2,figsize=(13,20))
for ax,config in zip(axes.flat,keypoint_configs):
    p=qualitative_path(config,'graf_1_to_2','keypoints1')
    if p.exists():
        remember(p);ax.imshow(plt.imread(p));ax.set_title(label(config))
    else:ax.text(.5,.5,'Saved figure unavailable',ha='center')
    ax.axis('off')
fig.tight_layout();plt.show();plt.close(fig)
fig,axes=plt.subplots(4,3,figsize=(19,12))
for row,config in zip(axes,['sift/bf_ratio','fast_brief/bf_ratio','orb/bf_ratio','superpoint_lightglue/lightglue']):
    for ax,kind in zip(row,('correct','incorrect','ransac_inliers')):
        p=qualitative_path(config,'graf_1_to_4',kind)
        if p.exists():remember(p);ax.imshow(plt.imread(p))
        else:ax.text(.5,.5,'Saved figure unavailable',ha='center')
        ax.set_title(label(config)+' | '+kind);ax.axis('off')
fig.tight_layout();plt.show();plt.close(fig)
table(graf_stats[graf_stats.is_primary][['config','pair_count','precision_mean','matching_score_mean','n_correct_mean',
 'accuracy_5px_mean','homography_error_px_mean','ransac_inliers_mean','ransac_reprojection_error_px_mean','pair_stage_total_ms_mean']])
note('BRIEF 不做方向归一化，在这组较强视角变化里出现明显错误匹配；这是与实现机制一致的现象。不能只从图片看线条数量判断方法好坏，也不能将内点图里的每条线称为 GT 正确。')
""")

md("""
## 24. 交互探索：场景、指标、曲线与任意两配置

在 Jupyter 中可自由选择全部主配置或 RootSIFT controls。静态 HTML 不支持 Python widget 回调，但前面完整静态图表已包含主要分析；本节默认图和配对表也保留普通输出。

最后的预算筛选仅用于阶段时间和描述子载荷；它不会保证真实帧率或峰值显存，也不会自动保证旋转/尺度适用性。
""")
code(r"""
def compare_configs(first='sift/bf_crosscheck',second='superpoint_lightglue/lightglue',scope='viewpoint'):
    tables=[learned_pairs,bf_pairs,pipeline_pairs] # 优先显示严格 matcher-only 对照。
    for source in tables:
        d=source[(source['first']==first)&(source['second']==second)&source.scope.eq(scope)].copy()
        if len(d):break
        reverse=source[(source['first']==second)&(source['second']==first)&source.scope.eq(scope)].copy()
        if len(reverse):
            d=reverse.copy();d[['first','second']]=d[['second','first']].to_numpy()
            for a,b in [('first_valid_count','second_valid_count'),('first_paired_mean','second_paired_mean')]:
                d[[a,b]]=d[[b,a]].to_numpy()
            d['delta_second_minus_first_mean']=-reverse.delta_second_minus_first_mean
            d['ci95_low']=-reverse.ci95_high;d['ci95_high']=-reverse.ci95_low
            break
    if first==second:
        note('请选择不同配置。');return
    if not len(d):
        note('当前预计算表没有这组比较；不能伪造配对区间。');return
    d=d[d.metric.isin(['accuracy_3px','accuracy_5px','precision','recall','pmr','matching_score','n_correct','homography_error_px','matching_ms','pair_stage_total_ms'])]
    d['interpretation']=d.apply(lambda r:('second lower' if r.ci95_high<0 else 'second higher' if r.ci95_low>0 else 'direction unresolved')+
                 ('; lower is better' if r.metric in LOWER_BETTER else '; higher is better'),axis=1)
    table(d[['first','second','metric','first_paired_mean','second_paired_mean','delta_second_minus_first_mean','ci95_low','ci95_high','paired_valid_count','matcher_only','interpretation']])

def scope_chart(scope='viewpoint',metric='accuracy_5px',include_controls=False):
    d=hp_stats[hp_stats.scope.eq(scope)&(hp_stats.is_primary if not include_controls else True)].copy()
    d=d.sort_values(metric+'_mean',ascending=metric not in LOWER_BETTER)
    factor=100 if metric in PERCENT else 1
    fig,ax=plt.subplots(figsize=(11,7));ax.barh(np.arange(len(d)),d[metric+'_mean']*factor,color=[COLORS[c] for c in d.config])
    ax.set_yticks(np.arange(len(d)),d.config.map(label));ax.set_title(scope+' | '+PRETTY.get(metric,metric));ax.set_xlabel('Percent (%)' if metric in PERCENT else PRETTY.get(metric,metric))
    fig.tight_layout();plt.show();plt.close(fig)

def one_curve(kind='rotation',metric='accuracy_5px',configs=tuple(FOCUS)):
    fig,ax=plt.subplots(figsize=(11,5));factor=100 if metric in PERCENT else 1
    for config in configs:
        d=syn_stats[syn_stats.config.eq(config)&syn_stats.transformation_type.eq(kind)].sort_values('transformation_strength')
        ax.plot(d.transformation_strength,d[metric+'_mean']*factor,'o-',label=label(config),color=COLORS[config])
        if metric+'_ci95_low' in d:ax.fill_between(d.transformation_strength.to_numpy(),factor*d[metric+'_ci95_low'].to_numpy(),factor*d[metric+'_ci95_high'].to_numpy(),color=COLORS[config],alpha=.07)
    ax.set(title=kind+' | descriptive source-cluster intervals',xlabel=TYPE_AXIS[kind],ylabel=PRETTY.get(metric,metric)+(' (%)' if metric in PERCENT else ''));ax.legend(ncol=2);ax.grid(alpha=.2)
    fig.tight_layout();plt.show();plt.close(fig)

def budget_filter(scope='viewpoint',budget_ms=100,cpu_only=False,memory_mib=4):
    d=primary_scope(scope).merge(devices,on='config')
    d=d[(d.pair_stage_total_ms_mean<=budget_ms)&(d.descriptor_pair_bytes_mean/2**20<=memory_mib)]
    if cpu_only:d=d[d.extraction_device.eq('cpu')&d.matching_device.eq('cpu')]
    table(d.sort_values('accuracy_5px_mean',ascending=False)[['config','accuracy_5px_mean','accuracy_5px_ci95_low','accuracy_5px_ci95_high',
       'n_correct_mean','failure_count','pair_stage_total_ms_mean','descriptor_pair_bytes_mean','extraction_device','matching_device']])

# 普通输出始终可读，widget 不是阅读已执行 notebook 的前提。
scope_chart()
one_curve()
compare_configs()
budget_filter()
""")
code(r"""
try:
    import ipywidgets as W
    metrics=['accuracy_5px','accuracy_3px','matching_score','precision','recall','pmr','n_correct','detector_repeatability',
             'feature_repeatability','homography_error_px','matching_ms','pair_stage_total_ms']
    options=[(label(c),c) for c in ORDER+CONTROLS]
    a=W.Dropdown(options=['illumination','viewpoint','overall'],value='viewpoint',description='Category')
    b=W.Dropdown(options=metrics,value='accuracy_5px',description='Metric')
    c=W.Checkbox(value=False,description='Include RootSIFT controls')
    display(W.VBox([W.HTML('<b>HPatches 指标探索</b>'),W.HBox([a,b,c]),W.interactive_output(scope_chart,{'scope':a,'metric':b,'include_controls':c})]))
    t=W.Dropdown(options=TYPES,value='rotation',description='Transform')
    m=W.Dropdown(options=metrics,value='accuracy_5px',description='Metric')
    cfg=W.SelectMultiple(options=options,value=tuple(FOCUS),description='Configs',rows=9,layout=W.Layout(width='450px'))
    display(W.VBox([W.HTML('<b>Synthetic：按 Ctrl / Cmd 多选配置</b>'),W.HBox([t,m]),cfg,W.interactive_output(one_curve,{'kind':t,'metric':m,'configs':cfg})]))
    f=W.Dropdown(options=options,value='sift/bf_crosscheck',description='First')
    s=W.Dropdown(options=options,value='superpoint_lightglue/lightglue',description='Second')
    cat=W.Dropdown(options=['illumination','viewpoint','overall'],value='viewpoint',description='Category')
    display(W.VBox([W.HTML('<b>任意两配置：共同有效 pair、方向和区间</b>'),W.HBox([f,s,cat]),W.interactive_output(compare_configs,{'first':f,'second':s,'scope':cat})]))
    cat2=W.Dropdown(options=['illumination','viewpoint','overall'],value='viewpoint',description='Category')
    budget=W.FloatLogSlider(value=100,base=10,min=1,max=3.3,step=.05,description='Stage ms',continuous_update=False)
    cpu=W.Checkbox(value=False,description='All CPU')
    mem=W.FloatSlider(value=4,min=.05,max=5,step=.05,description='Desc MiB',continuous_update=False)
    display(W.VBox([W.HTML('<b>部署预算筛选</b>'),W.HBox([cat2,cpu]),budget,mem,W.interactive_output(budget_filter,{'scope':cat2,'budget_ms':budget,'cpu_only':cpu,'memory_mib':mem})]))
except ImportError:
    note('ipywidgets 未安装：前面的静态结果完整，仍可直接调用 scope_chart / one_curve / compare_configs / budget_filter。')
""")

md("""
## 25. 可直接用于报告的条件性结论

下面将场景、可行部署和证据范围放在同一表中。表中的“最高”都是当前数据点估计；如果需要证明相对某个基线的方向，请读取§12/24中的具体配对区间。实时应用候选按阶段成本讨论，不承诺真实端到端帧率。
""")
code(r"""
conclusions=[]
for scope in ('illumination','viewpoint'):
    d=primary_scope(scope).merge(devices,on='config')
    names,value=leaders(d,'accuracy_5px')
    conclusions.append({'问题':scope+'：优先几何准确率','结论':f'{names} 点估计最高，H<=5px={100*value:.2f}%',
                        '限制':'需看配对 CI；失败纳入分母；不代表所有 pairs 胜出'})
    cpu=d[d.extraction_device.eq('cpu')&d.matching_device.eq('cpu')]
    names,value=leaders(cpu,'pair_stage_total_ms')
    conclusions.append({'问题':scope+'：最低 CPU 阶段成本','结论':f'{names}，{value:.2f} ms/pair',
                        '限制':'不是完整实时帧率；旋转/尺度适用性另查'})
for kind in ('rotation','scale','brightness','contrast','gamma'):
    d=endpoint_stats[endpoint_stats.is_primary&endpoint_stats.transformation_type.eq(kind)]
    names,value=leaders(d,'matching_score',4)
    conclusions.append({'问题':kind+'：端点匹配恢复','结论':f'{names} matching score 点估计最高：{100*value:.2f}%',
                        '限制':'固定八个来源；匹配恢复最高不保证全图 H 最准'})
table(pd.DataFrame(conclusions))
direction=[]
for source,family in [(bf_pairs,'BF control'),(learned_pairs,'Learned matcher control')]:
    d=source[source.scope.eq('viewpoint')&source.metric.eq('accuracy_5px')]
    for row in d.itertuples():
        direction.append({'family':family,'first':row.first,'second':row.second,'delta pp':100*row.delta_second_minus_first_mean,
          'CI low pp':100*row.ci95_low,'CI high pp':100*row.ci95_high,
          '当前方向证据':'second 优势' if row.ci95_low>0 else 'first 优势' if row.ci95_high<0 else '区间跨/触零，方向未明确'})
table(pd.DataFrame(direction))
""")

md("""
## 26. 能得出的结论与当前无法得出的结论

**现有数据支持：**

- 固定协议下各配置的检测/匹配、几何质量、失败、时间与描述子载荷比较。
- 按 illumination/viewpoint 和每种独立 synthetic 变换识别适用条件。
- 严格共享特征的 BF / LG / SG matcher 对照，以及各自质量—成本取舍。
- 序列/源图变化、长尾错误、局部 residual 与全图 GT error 的区别。
- 固定小样本中 FAST 参数、NMS 和 BRIEF 两种采样策略的观测差异。

**当前不能据此证明：**

- 在任意自然场景、真实 3D 视差或联合曝光/几何变化下有一个通用最优配置。
- 区间跨零的两个配置等价，或多次探索中的区间是经多重比较校正的显著性检验。
- 某 matcher 导致了提取器参数也同时变化的完整 pipeline 差异。
- 对真实 panorama 的最终 seam/ghosting/视觉质量、真实帧率或峰值 GPU 内存的结论。
- 合成八源图是独立的外部泛化测试；它们来自 HPatches，且不是随机场景总体样本。
- 没有模型训练数据与测试场景的潜在重叠，或已在全新硬件/环境复现。

已有实现说明：`../README.md`；指标定义：`../docs/part2_selection/METRIC_DEFINITIONS.md`；原有分析：`../docs/part2_selection/PART1_TO_PART2_SELECTION.md`。本 notebook 的解释与新增图表来自读取现有 CSV，不改变其指标语义。
""")
code(r"""
changed=[str(path.relative_to(ROOT)) for path,expected in INPUT_HASHES.items() if sha256(path)!=expected]
assert not changed, f'分析期间输入文件发生变化：{changed}'
assert len(hp)==9860 and len(syn)==5440 and len(graf)==34
print(f'完成：{len(INPUT_HASHES)} 个实际读取输入文件前后 SHA-256 一致；未写入任何 CSV、源码、模型或原有图片。')
print('所有新增曲线来自保存结果；没有运行 Part 1 或 Part 2 实验。')
""")

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {
    'kernelspec': {'display_name': 'Python 3 (project .venv)', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.10.11'},
    'part1_analysis': {'protocol': 'part1-17x40-v1', 'source_mode': 'saved CSV only',
                       'original_data_modified': False, 'primary_configurations': 17},
}
nbf.validate(notebook)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUTPUT)
print(f'Created {OUTPUT}: {len(cells)} cells')
