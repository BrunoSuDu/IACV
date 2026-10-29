"""Validate saved Part 2 data and produce report tables and PNG figures."""
from pathlib import Path
import json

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
    from experiments.plot_part2 import generate_plots
    generate_plots(results)
    print(f'Part 2 report tables: {output}',flush=True)
