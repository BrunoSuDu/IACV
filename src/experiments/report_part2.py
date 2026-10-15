"""Validate saved Part 2 data and produce tables plus an executed analysis notebook."""
from pathlib import Path
import ast
import contextlib
import io
import json
import os
import textwrap

import numpy as np
import pandas as pd
from PIL import Image

from experiments.protocol import reserve_outputs
from part2_pipeline import ROOT, digest_file, source_identity, write_json


def validate_results(results):
    results=Path(results)
    metadata=json.loads((results/'metadata.json').read_text(encoding='utf-8'))
    complete=json.loads((results/'complete.json').read_text(encoding='utf-8'))
    if metadata['run_id']!=complete['run_id'] or complete['protocol']!='part2-v1':
        raise ValueError('Inconsistent Part 2 completion identity')
    runs=pd.read_csv(results/'part2_runs.csv')
    edges=pd.read_csv(results/'part2_edges.csv')
    features=pd.read_csv(results/'part2_features.csv')
    latency_path=results/'part2_latency.csv'
    latency=pd.read_csv(latency_path) if latency_path.exists() else pd.DataFrame()
    configs=metadata['primary_configs']+metadata['auxiliary_configs']
    options=metadata['options']
    expected={(s['id'],c,float(t),int(r),b) for s in metadata['scenes'] for c in configs
              for t in options['thresholds'] for r in s['references'] for b in options['blends']}
    actual=set(runs[['scene','config','ransac_threshold_px','reference','blend']].itertuples(index=False,name=None))
    if len(runs)!=len(expected) or actual!=expected or complete['run_records']!=len(runs):
        raise ValueError('Incomplete/duplicate panorama inventory')
    if len(edges)!=complete['edge_records'] or len(features)!=complete['feature_records'] or len(latency)!=complete['latency_records']:
        raise ValueError('Incomplete edge/feature/latency inventory')
    for name,frame in [('runs',runs),('edges',edges),('features',features),('latency',latency)]:
        if len(frame) and (frame.run_id.nunique()!=1 or frame.run_id.iloc[0]!=complete['run_id']):
            raise ValueError(f'Inconsistent {name} run identity')
        if np.isinf(frame.select_dtypes(include='number').to_numpy()).any():
            raise ValueError(f'Inf in {name}')
    if edges.duplicated(['config','source_image','target_image','ransac_threshold_px']).any():
        raise ValueError('Duplicate estimated edge')
    if features.extraction_id.duplicated().any():raise ValueError('Duplicate extraction measurement')
    for _,group in edges.groupby(['feature_source','source_image','target_image']):
        for field in ('feature_sha256_image1','feature_sha256_image2','extraction_id_image1','extraction_id_image2'):
            if group[field].nunique()!=1:raise ValueError('Features are not shared across matcher controls')
    gt=edges[edges.has_ground_truth]
    for metric,(numerator,denominator) in {'pmr':('n_putative','n_features'),'precision':('n_correct','n_putative'),
           'matching_score':('n_correct','n_features'),'recall':('n_correct','n_correspondences')}.items():
        if not np.allclose(gt[metric],gt[numerator]/gt[denominator].replace(0,np.nan),equal_nan=True):
            raise ValueError(f'Incorrect {metric}')
    if edges.loc[~edges.has_ground_truth,['precision','recall','matching_score','homography_error_px']].notna().any().any():
        raise ValueError('GT metrics fabricated for a scene without GT')
    for row in runs.itertuples():
        if row.panorama_success:
            for relative in (row.panorama_file,row.crop_file):
                path=results/relative
                with Image.open(path) as image:image.verify()
            with Image.open(results/row.panorama_file) as image:
                if image.size!=(int(row.canvas_width),int(row.canvas_height)):
                    raise ValueError('PNG/canvas dimensions differ')
        elif not isinstance(row.failure_reason,str) or not row.failure_reason:
            raise ValueError('Missing failure reason')
    changed=[path for path,sha in metadata['inputs_sha256'].items() if digest_file(path)!=sha]
    if changed:raise ValueError(f'Experiment inputs changed: {changed}')
    return metadata,complete,runs,edges,features,latency


def build_report(results):
    results=Path(results).resolve()
    metadata,complete,runs,edges,features,latency=validate_results(results)
    output=results/'comparison'
    reserve_outputs([output])
    metrics=['panorama_success','overlap_rgb_mae','blend_boundary_rgb_jump','canvas_efficiency',
             'estimated_uncached_stages_ms','independent_edge_residual_px','manual_error_px']
    columns=[name for name in metrics if name in runs]
    runs.groupby(['is_primary','config','image_count','reference','ransac_threshold_px','blend'])[columns].mean().reset_index().to_csv(output/'run_summary.csv',index=False)
    gt=edges[edges.has_ground_truth].copy()
    if len(gt):
        gt.groupby(['is_primary','config','ransac_threshold_px'])[['precision','recall','pmr','matching_score',
         'homography_success','homography_error_px','accuracy_3px','accuracy_5px','ransac_inliers','ransac_reprojection_error_px']].agg(['mean','count']).to_csv(output/'ground_truth_summary.csv')
    keys=['scene','config','reference','ransac_threshold_px']
    average=runs[runs.blend.eq('average')]
    feather=runs[runs.blend.eq('feather')]
    if len(average) and len(feather):
        paired=average.merge(feather,on=keys,suffixes=('_average','_feather'),validate='one_to_one')
        paired['boundary_jump_delta_feather_minus_average']=paired.blend_boundary_rgb_jump_feather-paired.blend_boundary_rgb_jump_average
        paired['blend_ms_delta_feather_minus_average']=paired.blend_ms_feather-paired.blend_ms_average
        paired.to_csv(output/'blend_comparisons.csv',index=False)
    write_json(output/'validation.json',{'run_id':complete['run_id'],'run_records':len(runs),'edge_records':len(edges),
      'feature_records':len(features),'latency_records':len(latency),'panorama_successes':int(runs.panorama_success.sum()),
      'inputs_unchanged':True,'experiment_code_sha256':metadata['code_sha256'],'report_code_sha256':source_identity(),
      'no_population_ci':'GRAF is one sequence; Keble is one scene; reference/threshold/blend repeats are not independent scenes'})
    create_notebook(results,output)
    execute_notebook(output/'PART2_RESULTS_ANALYSIS.ipynb')
    print(f'Part 2 report and notebook: {output}',flush=True)


def create_notebook(results,output):
    import nbformat as nbf
    cells=[]
    def md(text):cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))
    def code(text):cells.append(nbf.v4.new_code_cell(textwrap.dedent(text).strip()))
    location=results.relative_to(ROOT).as_posix() if results.is_relative_to(ROOT) else results.as_posix()
    md('''
    # Part 2：彩色 panorama、几何与成本的实际实验

    读取已完成的 Part 2 CSV/PNG，不重新提取特征或运行模型。现有 GRAF 和 Keble 为主实验；手机照片可通过同一 CLI 作为可选扩展。

    主配置：SIFT+CC、ORB+CC、FAST+FREAK+CC、SP+LG、SP+SG。四个 auxiliary controls 独立标记：三个经典 Ratio 与 SP+BF CC。同特征的 matcher 与同 H 的 blending 分别受控比较。

    **重要口径：**GT 只用于评价；无 GT 的 Keble 不给出伪造 precision/recall/GT error。Keble 的独立边检查也是模型/匹配器相关的一致性诊断，不是 GT。GRAF 只有一个序列、Keble 只有一个场景，不提供虚假的总体置信区间；阈值、参考图和融合变化不是新的独立场景。
    ''')
    md('## 1. 库存、参数、硬件与数据身份')
    code(r'''
    from pathlib import Path
    import hashlib,json
    import numpy as np,pandas as pd
    import matplotlib.pyplot as plt
    from IPython.display import display,Markdown,Image

    def find_root():
        cwd=Path.cwd().resolve()
        for candidate in [cwd,*cwd.parents,cwd/'Assigment1']:
            if (candidate/'configs/part2_scenes.json').exists():return candidate
        raise FileNotFoundError('Start from Assigment1 or a directory inside it')
    ROOT=find_root()
    RESULTS=ROOT/RESULTS_LOCATION
    meta=json.loads((RESULTS/'metadata.json').read_text(encoding='utf-8'))
    complete=json.loads((RESULTS/'complete.json').read_text(encoding='utf-8'))
    runs=pd.read_csv(RESULTS/'part2_runs.csv');edges=pd.read_csv(RESULTS/'part2_edges.csv')
    features=pd.read_csv(RESULTS/'part2_features.csv')
    latency_path=RESULTS/'part2_latency.csv'
    latency=pd.read_csv(latency_path) if latency_path.exists() else pd.DataFrame()
    snapshot={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in RESULTS.glob('*.csv')}
    assert len(runs)==complete['run_records'] and len(edges)==complete['edge_records']
    primary=meta['primary_configs'];auxiliary=meta['auxiliary_configs']
    names={'sift/bf_crosscheck':'SIFT CC','orb/bf_crosscheck':'ORB CC','fast_freak/bf_crosscheck':'FAST+FREAK CC',
     'superpoint_lightglue/lightglue':'SP+LG','superpoint_superglue/superglue':'SP+SG',
     'sift/bf_ratio':'SIFT R','orb/bf_ratio':'ORB R','fast_freak/bf_ratio':'FAST+FREAK R','superpoint/bf_crosscheck':'SP CC'}
    def label(config):return names.get(config,config)
    palette=dict(zip(primary+auxiliary,plt.get_cmap('tab10')(np.linspace(0,1,len(primary+auxiliary)))))
    plt.rcParams.update({'figure.dpi':110,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':11})
    def table(frame):
        d=frame.copy()
        if 'config' in d:d['config']=d.config.map(label)
        display(d.style.format(precision=3,na_rep='—'))
    def note(text):display(Markdown(text))
    def values(frame):return frame.dropna() # Undefined values are never filled with zero.
    def show_frame(frame,title,columns):
        fig,axes=plt.subplots(1,len(columns),figsize=(5*len(columns),4),squeeze=False)
        for ax,column in zip(axes.flat,columns):
            d=frame.groupby('config')[columns].mean().reindex(primary)
            ax.barh(np.arange(len(d)),d[column],color=[palette[c] for c in d.index]);ax.set_yticks(np.arange(len(d)),[label(c) for c in d.index]);ax.set_title(column);ax.grid(axis='x',alpha=.15)
        fig.suptitle(title);fig.tight_layout();plt.show();plt.close(fig)
    table(runs.groupby(['is_primary','dataset','image_count']).agg(records=('config','size'),panorama_successes=('panorama_success','sum')).reset_index())
    display(pd.DataFrame([{'protocol':meta['protocol'],'python':meta['python'],'opencv':meta['opencv'],
       'gpu':meta.get('gpu'),'cuda':meta.get('cuda'),'primary_configs':len(primary),'auxiliary_configs':len(auxiliary)}]))
    print('Parameters:',meta['options'])
    print('Dataset scenes:',[(s['id'],len(s['images']),s['references']) for s in meta['scenes']])
    ''')
    cells[-1].source=cells[-1].source.replace('RESULTS_LOCATION',repr(location))
    md('''
    ## 2. 两图匹配与 GT 几何：固定 3px 基线

    GRAF 的两个 pairs 只提供局部证据。Matching score、precision、recall 和 PMR 是 pair 宏平均；同时给出分母。H error 是源图四角的 GT transfer error，和 RANSAC 内点残差不同。
    ''')
    code(r'''
    gt=edges[edges.has_ground_truth & edges.is_primary & edges.ransac_threshold_px.eq(3)]
    if len(gt):
        metrics=['pmr','precision','matching_score','recall','n_features','n_putative','n_correct','n_correspondences',
                 'homography_error_px','accuracy_5px','ransac_inliers','ransac_reprojection_error_px']
        summary=gt.groupby('config')[metrics].mean().reset_index()
        table(summary)
        d=summary.set_index('config').reindex(primary)
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        m=d[['pmr','precision','matching_score','recall']].to_numpy()*100
        im=axes[0].imshow(m,aspect='auto',vmin=0,vmax=100,cmap='YlGnBu')
        axes[0].set_xticks(range(4),['PMR','Precision','Score','Recall']);axes[0].set_yticks(range(len(d)),[label(c) for c in d.index]);axes[0].set_title('GRAF matching (%)')
        for i in range(len(d)):
            for j in range(4):axes[0].text(j,i,f'{m[i,j]:.1f}',ha='center',va='center',color='white' if m[i,j]>60 else 'black')
        fig.colorbar(im,ax=axes[0],fraction=.04)
        axes[1].barh(range(len(d)),d.homography_error_px,color=[palette[c] for c in d.index]);axes[1].set_yticks(range(len(d)),[label(c) for c in d.index]);axes[1].set_xlabel('Mean finite GT corner error (px)');axes[1].set_title('GT geometry; failures remain separate')
        fig.tight_layout();plt.show();plt.close(fig)
        table(gt[['config','source_image','target_image','n_features','n_putative','n_correct','n_correspondences','homography_success','homography_error_px']])
    else:note('本输入没有 GT，以下无 GT 指标不冒充匹配正确性或绝对几何准确率。')
    ''')
    md('''
    ## 3. RANSAC 阈值：内点增多是否使结果更好？

    同一 config/edge 在四个阈值下共享 features 和 raw matches。阈值是 RANSAC 内点筛选阈值；GT 评价准确率阈值仍固定 5px。失败进入准确率分母，有限误差是条件统计。单次 seed=0 的扫描不代表随机估计器的全分布。
    ''')
    code(r'''
    d=edges[edges.is_primary & edges.has_ground_truth]
    if len(d):
        grouped=d.groupby(['config','ransac_threshold_px'])[['accuracy_5px','ransac_inliers','homography_error_px','ransac_reprojection_error_px']].mean()
        fig,axes=plt.subplots(1,4,figsize=(19,4))
        for ax,metric in zip(axes,['accuracy_5px','ransac_inliers','homography_error_px','ransac_reprojection_error_px']):
            for config in primary:
                part=grouped.loc[config];factor=100 if metric=='accuracy_5px' else 1
                ax.plot(part.index,part[metric]*factor,'o-',label=label(config),color=palette[config])
            ax.set(xlabel='RANSAC threshold (px)',title=metric);ax.grid(alpha=.2)
        axes[-1].legend(fontsize=8);fig.tight_layout();plt.show();plt.close(fig)
        table(grouped.reset_index())
    ''')
    md('''
    ## 4. 实际 panorama：全部主配置、全部主场景

    以下为 3px、各 scene 默认参考、平均融合的实际结果。图片展示包含全部有效内容的画布；外部黑区由 valid mask 标识，不是通过像素黑色推断有效性。失败以文字保留。完整阈值/参考/融合输出位于原结果目录。
    ''')
    code(r'''
    scene_defaults={s['id']:s['references'][0] for s in meta['scenes']}
    baseline=runs[runs.is_primary & runs.ransac_threshold_px.eq(3) & runs.blend.eq('average')].copy()
    baseline=baseline[baseline.apply(lambda r:r.reference==scene_defaults[r.scene],axis=1)]
    for scene in meta['scenes']:
        d=baseline[baseline.scene.eq(scene['id'])]
        if not len(d):continue
        note('### '+scene['id'])
        fig,axes=plt.subplots(len(primary),1,figsize=(14,3.6*len(primary)),squeeze=False)
        for ax,config in zip(axes.flat,primary):
            row=d[d.config.eq(config)]
            if len(row) and row.iloc[0].panorama_success:
                r=row.iloc[0];ax.imshow(plt.imread(RESULTS/r.panorama_file));ax.set_title(label(config)+f' | {int(r.canvas_width)} x {int(r.canvas_height)}')
            else:ax.text(.05,.5,label(config)+' | failure: '+(str(row.iloc[0].failure_reason) if len(row) else 'not measured'),transform=ax.transAxes)
            ax.axis('off')
        fig.tight_layout();plt.show();plt.close(fig)
    ''')
    md('''
    ## 5. 同一物理位置的局部比较

    每个 scene 使用原始中央输入图中预先规定的中心三分之一区域；输出 panorama 通过保存的矩阵映射回这一区域。各配置比较同一物理位置，不在每张结果里各挑一块好看的区域。额外重采样只用于展示，完整 panorama 未改变。
    ''')
    code(r'''
    for scene in [s for s in meta['scenes'] if len(s['images'])>=3]:
        d=baseline[baseline.scene.eq(scene['id'])]
        if not len(d):continue
        fig,axes=plt.subplots(1,len(primary),figsize=(4*len(primary),4),squeeze=False)
        for ax,config in zip(axes.flat,primary):
            row=d[d.config.eq(config)]
            if len(row) and row.iloc[0].panorama_success:ax.imshow(plt.imread(RESULTS/row.iloc[0].crop_file))
            else:ax.text(.1,.5,'failure')
            ax.set_title(label(config));ax.axis('off')
        fig.suptitle(scene['id']+' | identical original-image ROI');fig.tight_layout();plt.show();plt.close(fig)
    ''')
    md('''
    ## 6. 中央参考与左侧参考：坐标选择、画布和投影失真

    两个参考策略复用完全相同的 graph-edge H，通过求逆/组合切换坐标。它没有新增匹配或独立几何观测；不能将同一图解在两套坐标里的变化解释为“重新估计更准确”。观察投影形状、画布效率、重采样和接缝。Keble c→a 检查在固定 a 坐标中计算，所以仅切换参考时应保持一致。
    ''')
    code(r'''
    triples=runs[runs.is_primary & runs.image_count.ge(3) & runs.ransac_threshold_px.eq(3) & runs.blend.eq('average')]
    table(triples[['config','scene','reference','panorama_success','canvas_width','canvas_height','canvas_efficiency',
      'overlap_rgb_mae','independent_edge_residual_px','independent_edge_valid_count']])
    for scene in triples.scene.unique():
        refs=sorted(triples[triples.scene.eq(scene)].reference.unique())
        fig,axes=plt.subplots(len(primary),len(refs),figsize=(8*len(refs),3.5*len(primary)),squeeze=False)
        for row_axes,config in zip(axes,primary):
            for ax,ref in zip(row_axes,refs):
                row=triples[triples.scene.eq(scene)&triples.config.eq(config)&triples.reference.eq(ref)]
                if len(row) and row.iloc[0].panorama_success:ax.imshow(plt.imread(RESULTS/row.iloc[0].panorama_file))
                else:ax.text(.1,.5,'failure')
                ax.set_title(label(config)+f' | reference index {ref}');ax.axis('off')
        fig.tight_layout();plt.show();plt.close(fig)
    ''')
    md('''
    ## 7. 无 GT 场景的独立边检查

    主三图图使用 a→b、c→b。额外 c→a 独立匹配/估计，其内点没有用于主图解；用这些点检验主图组合出的 c→a。它能够发现链式图解与额外对应不一致，仍受 matcher、重复纹理和内点选择影响，不能作为绝对 GT accuracy 或跨方法唯一排名。未提供人工标注时，manual error 留 NaN。
    ''')
    code(r'''
    independent=triples[triples.reference.eq(triples.reference.max())]
    if len(independent):
        show_frame(independent,'Independent unused-edge diagnostic (not GT)',['independent_edge_residual_px'])
        table(independent[['config','scene','independent_edge_available','independent_edge_valid_count','independent_edge_residual_px','manual_point_count','manual_error_px']])
    failures=runs[~runs.panorama_success]
    if len(failures):table(failures[['config','scene','reference','ransac_threshold_px','blend','homography_success','failure_reason']])
    else:note('本次 panorama inventory 中无渲染失败；这不证明每个 H 或每个接缝都正确。')
    ''')
    md('''
    ## 8. 阈值对三图实际输出的影响

    每行是同一配置，列为不同 RANSAC 阈值，参考和平均融合固定。阈值变化影响 H 和图像，不只影响表中的内点数。图像来自所有预先指定阈值，不按结果挑选。
    ''')
    code(r'''
    for scene in [s for s in meta['scenes'] if len(s['images'])>=3]:
        thresholds=meta['options']['thresholds'];ref=scene['references'][0]
        fig,axes=plt.subplots(len(primary),len(thresholds),figsize=(5*len(thresholds),3*len(primary)),squeeze=False)
        for row_axes,config in zip(axes,primary):
            for ax,t in zip(row_axes,thresholds):
                d=runs[runs.scene.eq(scene['id'])&runs.config.eq(config)&runs.reference.eq(ref)&runs.ransac_threshold_px.eq(t)&runs.blend.eq('average')]
                if len(d) and d.iloc[0].panorama_success:ax.imshow(plt.imread(RESULTS/d.iloc[0].crop_file))
                else:ax.text(.1,.5,'failure')
                ax.set_title(label(config)+f' | {t:g}px');ax.axis('off')
        fig.suptitle(scene['id']+' | same original-image ROI');fig.tight_layout();plt.show();plt.close(fig)
    ''')
    md('''
    ## 9. 平均融合 vs feathering：同一 H 和 mask 的对照

    `overlap_rgb_mae` 是融合前 warp 图像差，受曝光和几何共同影响，两个 blend 应相同。`blend_boundary_rgb_jump` 测有效相邻像素在贡献图像集合改变处的色差；仅在同 H/mask 的配对中诊断接缝过渡，天然图像边缘也影响绝对值。边界跳变下降不证明几何误差改善。
    ''')
    code(r'''
    keys=['scene','config','reference','ransac_threshold_px']
    a=runs[runs.blend.eq('average')];f=runs[runs.blend.eq('feather')]
    if len(a) and len(f):
        blends=a.merge(f,on=keys,suffixes=('_average','_feather'),validate='one_to_one')
        b=blends[blends.is_primary_average & blends.ransac_threshold_px.eq(3)]
        table(b[keys+['blend_boundary_rgb_jump_average','blend_boundary_rgb_jump_feather','overlap_rgb_mae_average','overlap_rgb_mae_feather']])
        if len(triples):
            scene=triples.scene.iloc[0];ref=scene_defaults[scene]
            fig,axes=plt.subplots(len(primary),2,figsize=(11,3.5*len(primary)),squeeze=False)
            for row_axes,config in zip(axes,primary):
                for ax,blend in zip(row_axes,['average','feather']):
                    d=runs[runs.scene.eq(scene)&runs.config.eq(config)&runs.reference.eq(ref)&runs.ransac_threshold_px.eq(3)&runs.blend.eq(blend)]
                    if len(d) and d.iloc[0].panorama_success:ax.imshow(plt.imread(RESULTS/d.iloc[0].crop_file))
                    else:ax.text(.1,.5,'failure')
                    ax.set_title(label(config)+' | '+blend);ax.axis('off')
            fig.tight_layout();plt.show();plt.close(fig)
    else:note('本次仅运行一种融合；CLI --blends average feather 可在新输出目录生成受控对照。')
    ''')
    md('''
    ## 10. 完整运行时间与阶段成本

    `warm_e2e_ms` 是 fresh I/O→提取→匹配→RANSAC→画布→warp→平均融合的真实 wall-clock 测量，模型已初始化，无特征/匹配缓存；排除 GT、诊断和 PNG/CSV 保存。`estimated_uncached_stages_ms` 是分阶段测量的加和，不能冒充 end-to-end。`cached_request_wall_ms` 仅是缓存后合成成本。

    first request 是 matcher 初始化后第一次 uncached 请求，但 extractor/进程/OS 可能已 warm；初始化耗时独立记录，不声称进行了物理冷启动测试。CPU/GPU 设备分开解释。
    ''')
    code(r'''
    if len(latency):
        table(latency[['config','scene','image_count','success','first_request_ms','warm_e2e_ms','warm_e2e_std_ms','matcher_setup_ms','shared_extractor_setup_ms','device','failure_reason']])
        d=latency[latency.image_count.ge(3)]
        if len(d):show_frame(d,'Measured uncached complete request; initialized models',['first_request_ms','warm_e2e_ms'])
    d=baseline[baseline.image_count.ge(3)]
    if len(d):
        show_frame(d,'Different timing boundaries — do not confuse',['estimated_uncached_stages_ms','cached_request_wall_ms'])
        table(d[['config','scene','extraction_ms','matching_ms','ransac_ms','composition_ms','canvas_ms','warp_ms','blend_ms']])
    ''')
    md('''
    ## 11. 显存、描述子载荷与画布

    GPU peaks 是每配置执行阶段的真实 PyTorch allocated/reserved 峰值，包含当时驻留的共享 extractor/features；reserved pool 不代表张量实际使用量。它不是驱动层全 GPU 内存，也不是每个 scene 独立峰值。描述子载荷和 CPU 画布是另外的成本。
    ''')
    code(r'''
    costs=runs[runs.is_primary].groupby('config')[['gpu_peak_allocated_bytes','gpu_peak_reserved_bytes','descriptor_payload_bytes']].max().reset_index()
    for col in ['gpu_peak_allocated_bytes','gpu_peak_reserved_bytes','descriptor_payload_bytes']:costs[col.replace('_bytes','_MiB')]=costs[col]/2**20
    table(costs.drop(columns=['gpu_peak_allocated_bytes','gpu_peak_reserved_bytes','descriptor_payload_bytes']))
    table(features.groupby('feature_source').agg(unique_extractions=('extraction_id','nunique'),mean_features=('features_image1_total','mean'),bytes_per_descriptor=('bytes_per_descriptor','first')).reset_index())
    ''')
    md('''
    ## 12. Ratio/CC 与学习 matcher 的受控比较

    auxiliary 不混入五个主配置。比较同一 source/target、同阈值的边；features 和 extraction IDs 同时相等才允许 matcher-only 解读。表中 delta=second−first，时间/误差越低越好，correct/score/GT accuracy 越高越好。每个真实边是配对单位，不把四阈值或重复 scene 当独立场景。
    ''')
    code(r'''
    controls=pd.read_csv(RESULTS/'shared_feature_validation.csv')
    assert controls.shared_features_and_extraction.all();table(controls)
    control_pairs=[('sift/bf_ratio','sift/bf_crosscheck'),('orb/bf_ratio','orb/bf_crosscheck'),
      ('fast_freak/bf_ratio','fast_freak/bf_crosscheck'),('superpoint/bf_crosscheck','superpoint_lightglue/lightglue'),
      ('superpoint_lightglue/lightglue','superpoint_superglue/superglue')]
    pairs=[]
    base=edges[edges.ransac_threshold_px.eq(3)&~edges.diagnostic_only]
    for first,second in control_pairs:
        left=base[base.config.eq(first)];right=base[base.config.eq(second)]
        joined=left.merge(right,on=['source_image','target_image'],suffixes=('_first','_second'),validate='one_to_one')
        if not len(joined):continue
        for field in ['feature_sha256_image1','feature_sha256_image2','extraction_id_image1','extraction_id_image2']:
            assert joined[field+'_first'].equals(joined[field+'_second'])
        for metric in ['matching_ms','ransac_inliers','ransac_reprojection_error_px','homography_error_px','n_correct','matching_score','accuracy_5px']:
            valid=joined[metric+'_first'].notna()&joined[metric+'_second'].notna()
            delta=joined.loc[valid,metric+'_second']-joined.loc[valid,metric+'_first']
            pairs.append({'first':label(first),'second':label(second),'metric':metric,'paired_valid_edges':int(valid.sum()),
                           'mean_delta_second_minus_first':delta.mean() if len(delta) else np.nan})
    table(pd.DataFrame(pairs))
    note('这些是固定小集的描述性配对差，没有将其包装成总体显著性结论。')
    ''')
    md('''
    ## 13. 匹配图：raw、RANSAC inliers 与 GT correct/incorrect

    图片最多显示 100 条、按距离/置信度排序；定量使用完整集合。只有 GRAF 有 GT correct/incorrect 标签，Keble 的 inlier 不称为 GT 正确。
    ''')
    code(r'''
    d=edges[edges.is_primary & edges.ransac_threshold_px.eq(3) & edges.has_ground_truth]
    if len(d):
        target=d.target_image.iloc[-1]
        fig,axes=plt.subplots(len(primary),3,figsize=(19,3.5*len(primary)),squeeze=False)
        for row_axes,config in zip(axes,primary):
            selected=d[d.config.eq(config)&d.target_image.eq(target)]
            for ax,kind in zip(row_axes,['correct','incorrect','inliers']):
                if len(selected):
                    path=RESULTS/selected.iloc[0].matches_directory/(kind+'.png')
                    if path.exists():ax.imshow(plt.imread(path))
                ax.set_title(label(config)+' | '+kind);ax.axis('off')
        fig.tight_layout();plt.show();plt.close(fig)
    ''')
    md('''
    ## 14. 数据驱动结论与 Part 1 的衔接

    下表使用已保存的数据计算，不预设学习或经典配置获胜。GRAF 的 GT、Keble 的独立边检查和融合过渡属于不同目标，不能构成任意总分。
    ''')
    code(r'''
    conclusions=[]
    if len(gt):
        means=gt.groupby('config').homography_error_px.mean().dropna()
        if len(means):
            c=means.idxmin();conclusions.append({'问题':'GRAF 3px baseline：有限 GT corner error','观测':f'{label(c)} 最低：{means[c]:.3f}px','边界':'仅两个 pairs；失败和 GT accuracy 同看'})
    d=triples[(triples.reference==triples.reference.max()) & triples.panorama_success] if len(triples) else triples
    if len(d) and d.independent_edge_residual_px.notna().any():
        row=d.loc[d.independent_edge_residual_px.idxmin()]
        conclusions.append({'问题':'三图独立边一致性','观测':f'{label(row.config)} 当前最低：{row.independent_edge_residual_px:.3f}px','边界':'独立边内点依赖方法，不是 GT'})
    if len(latency):
        d=latency[latency.image_count.ge(3)&latency.success]
        if len(d):
            row=d.loc[d.warm_e2e_ms.idxmin()]
            conclusions.append({'问题':'三图实际完整请求时间','观测':f'{label(row.config)} 当前最低：{row.warm_e2e_ms:.2f}ms','边界':'记录硬件/初始化模型；单场景，不等于通用实时保证'})
    if len(a) and len(f):
        valid=blends.panorama_success_average & blends.panorama_success_feather
        delta=blends.loc[valid,'blend_boundary_rgb_jump_feather']-blends.loc[valid,'blend_boundary_rgb_jump_average']
        conclusions.append({'问题':'同 H/mask 的 feathering 过渡','观测':f'{int(delta.lt(0).sum())}/{len(delta)} 配对的边界跳变下降','边界':'重复阈值/参考不是独立样本；不证明几何改善'})
    table(pd.DataFrame(conclusions))
    note('**需回到 Part 1 验证的解释：**SIFT 的几何稳定性、ORB/FREAK 的成本取舍、LG/SG 的质量—延迟差异，必须结合上面的实际图像、失败与独立评价。输入主要是建筑场景，没有足够场景证明所有旋转、尺度或真实 3D 视差下的泛化。手机三图和更大 HPatches 子集仍是可选扩展。')
    ''')
    md('''
    ## 15. 可继续使用的入口和交付边界

    项目根目录运行 `python run_part2.py` 生成完整主实验与报告；已有输出目录会拒绝覆盖，复现请传全新 `--output`。

    可选手机三图：`python run_part2.py --images left.jpg centre.jpg right.jpg --scene-id phone_triplet --output results/part2-phone-v1`。使用项目 `.venv`，图片参数为实际路径；所有方法、参考和阈值采用同一规则。人工独立评价点可以通过 scene manifest 的 `evaluation_points` JSON 接入。

    本 notebook 的单元仅读取已生成 CSV/PNG，不运行模型。没有人工 GT 的图像保持无 GT；结果没有独立 scene 总体 CI。更好的融合、手机拍摄和 HPatches 扩展不冒充已经完成的实验。
    ''')
    code(r'''
    assert all(hashlib.sha256(path.read_bytes()).hexdigest()==sha for path,sha in snapshot.items())
    print(f'Analysis complete: {len(runs)} panorama records, {len(edges)} edge records; all read CSV hashes unchanged.')
    ''')
    book=nbf.v4.new_notebook(cells=cells)
    book.metadata={'kernelspec':{'name':'python3','display_name':'Python 3 (project .venv)','language':'python'},
                   'language_info':{'name':'python','version':'3.10'},'part2_analysis':{'source':'saved CSV/PNG only'}}
    for cell in cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    nbf.write(book,output/'PART2_RESULTS_ANALYSIS.ipynb')


def execute_notebook(path):
    """One shared IPython context, avoiding external TCP kernel requirements."""
    os.environ.setdefault('IPYTHONDIR',str(ROOT/'tmp/part2_notebook_ipython'))
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'tmp/part2_notebook_matplotlib'))
    import nbformat
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from traitlets.config import Config
    import matplotlib
    from matplotlib_inline.backend_inline import configure_inline_support
    from nbconvert import HTMLExporter
    config=Config();config.HistoryManager.hist_file=':memory:'
    shell=InteractiveShell.instance(config=config)
    backend='module://matplotlib_inline.backend_inline'
    matplotlib.use(backend);configure_inline_support(shell,backend)
    book=nbformat.read(path,as_version=4);count=0
    try:
        for i,cell in enumerate(book.cells):
            if cell.cell_type!='code':continue
            count+=1;cell.execution_count=count;cell.outputs=[]
            with capture_output(stdout=True,stderr=True,display=True) as captured:
                result=shell.run_cell(cell.source,store_history=False)
            for name,text in [('stdout',captured.stdout),('stderr',captured.stderr)]:
                if text:cell.outputs.append(nbformat.v4.new_output('stream',name=name,text=text))
            for output in captured.outputs:
                cell.outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
            error=result.error_before_exec or result.error_in_exec
            if error:raise RuntimeError(f'Part 2 notebook cell {i+1}: {error}') from error
            print(f'  notebook cell {i+1}/{len(book.cells)} complete',flush=True)
        book.metadata['part2_analysis']['execution']='all code cells in shared IPython context with project Python'
    finally:nbformat.write(book,path)
    nbformat.validate(book)
    html,_=HTMLExporter(template_name='lab',exclude_input=True).from_notebook_node(book)
    Path(path).with_suffix('.html').write_text(html,encoding='utf-8')
