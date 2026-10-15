"""Read saved Part 2 outputs and explain the unused c->a diagnostic counterexample.

This is post-hoc analysis, not a change to the experiment, matcher or graph.
"""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from image_io import load_image
from part2_pipeline import digest_file,write_json
from stitching import plan_canvas,warp_images,project_points


def main():
    results=ROOT/'results/part2-v1';out=results/'comparison'
    targets=[out/name for name in ['unused_edge_diagnostics.csv','unused_edge_matches.png',
                                   'case_study_provenance.json','PART2_RESULTS.md']]
    if any(path.exists() for path in targets):
        raise FileExistsError('Case study already exists; inspect it without overwriting')
    csvs=[results/name for name in ['part2_runs.csv','part2_edges.csv','part2_features.csv','part2_latency.csv']]
    identities={str(path.relative_to(ROOT)):digest_file(path) for path in csvs}
    runs,edges,features,latency=[pd.read_csv(path) for path in csvs]
    labels={'sift/bf_crosscheck':'SIFT CC','orb/bf_crosscheck':'ORB CC',
      'fast_freak/bf_crosscheck':'FAST+FREAK CC','superpoint_lightglue/lightglue':'SP+LG',
      'superpoint_superglue/superglue':'SP+SG'}
    ordered=list(labels)
    triples=runs[runs.is_primary & runs.scene.eq('keble_abc') & runs.reference.eq(1) & runs.blend.eq('average')]
    rows=[]
    for row in triples.itertuples():
        if not row.panorama_success:continue
        paths=json.loads(row.input_images)
        transforms=[np.asarray(H) for H in json.loads(row.H_to_reference)]
        images=[load_image(path)[0] for path in paths]
        plan=plan_canvas([image.shape for image in images],transforms)
        _,masks=warp_images(images,plan)
        overlap=int((masks[0]&masks[2]).sum())
        selected=edges[edges.config.eq(row.config)&edges.source_image.eq(paths[2])&
                       edges.target_image.eq(paths[0])&edges.ransac_threshold_px.eq(row.ransac_threshold_px)]
        edge=selected.iloc[0]
        def keypoints(image):
            feature=features[features.feature_source.eq(edge.feature_source)&features.image.eq(image)].iloc[0]
            with np.load(results/feature.features_file) as data:return data['keypoints'][:,:2]
        first,second=keypoints(paths[2]),keypoints(paths[0])
        with np.load(results/edge.edge_file) as data:
            indices=data['indices'];inliers=data['inliers']
        predicted=project_points(first[indices[:,0]],np.linalg.inv(transforms[0])@transforms[2])
        error=np.linalg.norm(predicted-second[indices[:,1]],axis=1)
        rows.append({'config':row.config,'ransac_threshold_px':row.ransac_threshold_px,
          'raw_matches':len(error),'diagnostic_inliers':int(inliers.sum()),
          'diagnostic_own_fit_mean_px':edge.ransac_reprojection_error_px,
          'main_graph_error_of_diagnostic_inliers_px':float(np.mean(error[inliers])) if inliers.any() else np.nan,
          'raw_matches_within_3px_of_main_graph':int((error<=3).sum()),
          'diagnostic_inliers_within_3px_of_main_graph':int(((error<=3)&inliers).sum()),
          'estimated_a_c_overlap_pixels':overlap,
          'estimated_a_c_overlap_fraction_of_smaller_warp':overlap/min(int(masks[0].sum()),int(masks[2].sum())),
          'matches_directory':edge.matches_directory})
    diagnosis=pd.DataFrame(rows);diagnosis.to_csv(targets[0],index=False,encoding='utf-8-sig')
    base=diagnosis[diagnosis.ransac_threshold_px.eq(3)].set_index('config').loc[ordered].reset_index()
    fig,axes=plt.subplots(3,1,figsize=(17,16))
    for ax,config in zip(axes,[ordered[0],ordered[3],ordered[4]]):
        row=base[base.config.eq(config)].iloc[0]
        ax.imshow(plt.imread(results/row.matches_directory/'inliers.png'))
        ax.set_title(f'{labels[config]} | own-fit mean {row.diagnostic_own_fit_mean_px:.2f}px; '
                     f'main-graph discrepancy {row.main_graph_error_of_diagnostic_inliers_px:.2f}px',fontsize=13)
        ax.axis('off')
    fig.tight_layout();fig.savefig(targets[1],dpi=120,bbox_inches='tight');plt.close(fig)

    gt=edges[edges.is_primary&edges.has_ground_truth&edges.ransac_threshold_px.eq(3)].groupby('config')
    means=gt[['precision','recall','homography_error_px','accuracy_5px']].mean().loc[ordered]
    speed=latency[latency.image_count.eq(3)].set_index('config').loc[ordered]
    report=['# Part 2 实际结果与解释','',
      '正式运行 `part2-v1` 已完成：5 个主配置、4 个辅助对照、4 个 RANSAC 阈值、两种参考和两种融合，共 432 条记录，432 组 panorama/mask/crop。24 组唯一特征提取、180 条去重边记录、25 组完整请求计时。',
      '', '这些是六张输入、一个 GRAF 序列和一个 Keble 场景上的受控结果，不是 432 个独立样本。全部成功渲染不等于全部 GT 几何正确。',
      '', '## 基线 3px：几何与完整请求时间','',
      '| 主配置 | GRAF precision | GRAF recall | GRAF 四角 GT error（px） | GRAF H ≤5px | Keble 三图完整时间 ± 测量标准差（ms） |',
      '| --- | --- | --- | --- | --- | --- |']
    for config in ordered:
        m=means.loc[config];s=speed.loc[config]
        report.append(f'| {labels[config]} | {m.precision:.3f} | {m.recall:.3f} | {m.homography_error_px:.3f} | '
                      f'{int(round(m.accuracy_5px*2))}/2 | {s.warm_e2e_ms:.1f} ± {s.warm_e2e_std_ms:.1f} |')
    report+=['',
      'GRAF 是两个 pair 的宏平均；ORB 的 img1→img4 error 为 6.664px，虽然 H 返回且 panorama 生成成功，仍未通过 5px 准确率标准。SP+SG 在这两个 pair 的平均 GT error 最低；不能据此宣称它在所有场景最佳。',
      '',
      'ORB 的本次三图完整请求最快；这里包含 I/O、提取、匹配、RANSAC、warp 和平均融合。LG 与 SG 的完整时间接近，但分阶段 matcher 成本不同，不能由这一组 wall-clock 均值推出两者 matcher 成本相同。阶段和完整请求是不同测量，详见 notebook。完整请求约 0.37–0.77 秒，当前实现尚不能直接宣称达到实时帧率。',
      '', '## 阈值、参考和融合','',
      'RANSAC 阈值不存在本小集上统一最优值：GRAF 平均 GT error，SIFT 在 2px 最低，ORB 在 5px 最低，FREAK 在 3px 最低，LG 在 1px 最低，SG 在 3px 最低。它们是同一小集上的探索性扫描，正式比较仍采用预先确定的 3px，不将扫描最优值包装成独立验证结果。',
      '',
      'Keble 中央参考的画布效率约 89–90%，第一张图参考约 74–75%；后者画布更大、投影形状更斜。两者共享边 H，仅改变坐标与重采样，不能称为独立的准确率改善。',
      '',
      '216/216 个固定 H/mask 的融合配对中，feather 的边界颜色跳变低于 average。Keble 3px 五主配置由约 8.79–9.04 降到 3.31–3.61。融合前 overlap RGB MAE 完全相同，说明这项改进属于颜色过渡，不是几何估计变好；天然图像边缘也影响跳变指标。',
      '', '## 需要保留的反例：额外 c→a 边','',
      '额外 c→a 不用于主拼接。LG/SG 在此边的 RANSAC 自身内点残差很小，但与主图组合的 c→a 严重矛盾：','',
      '| 方法 | raw matches | 额外边内点 | 额外边自身拟合（px） | 这些内点相对主图的误差（px） | 内点中距主图 ≤3px |',
      '| --- | --- | --- | --- | --- | --- |']
    for row in base.itertuples():
        report.append(f'| {labels[row.config]} | {row.raw_matches} | {row.diagnostic_inliers} | '
          f'{row.diagnostic_own_fit_mean_px:.3f} | {row.main_graph_error_of_diagnostic_inliers_px:.3f} | '
          f'{row.diagnostic_inliers_within_3px_of_main_graph}/{row.diagnostic_inliers} |')
    report+=['',
      '主图解估算的 a/c 重叠约 5.6 万 pixels，明显小于 a/b、c/b 各约 22–24 万 pixels；它并非完全没有重叠。检查匹配图可见重复窗户和建筑结构产生了很有迷惑性的对应，LG/SG 额外边的 RANSAC 会支持与主图不一致的结构匹配。重复纹理与较窄共视范围是有图像证据支持的解释，但没有人工 GT，不能严格断言每个对应的真实标签。',
      '',
      '因此，大量内点与低自身重投影残差并不足以证明全景几何正确；这条边也不能作为独立 GT 给五种方法排名。更稳妥的工程入口仍是相邻重叠图 a→b、c→b，并保留额外边作为冲突告警。若下一步需要绝对评价，应在原图独立标注共视点，而不是拿主图估计充当 GT。',
      '', '![额外边对应的反例](unused_edge_matches.png)',
      '', '## 与 Part 1 的衔接及交付边界','',
      'Part 1 的大集实验用于预选和讨论旋转、尺度、曝光、viewpoint 鲁棒性；本 Part 2 的现有图像验证拼接流程、受控因素和实际输出。FREAK 在 GRAF 上的好结果并不消除 Part 1 的困难尺度风险；SG 在 GRAF 上更低的误差也不能抵消该重复建筑额外边的失败。',
      '',
      '本次 GPU 为 RTX 3070 Ti Laptop GPU。LG/SG 配置阶段的峰值 allocated 约 395/396 MiB，reserved 488/552 MiB，包含当时驻留的共享 SuperPoint 和 features；它不代表任意手机分辨率都能使用相同显存。',
      '',
      '手机三图已提供同一 CLI 入口，当前未用用户手机照片运行；它是可选扩展。人工独立对应未提供，manual error 保持 NaN。更大 HPatches 拼接实验、曝光补偿和多带融合也没有冒充本次已完成内容。',
      '',
      '25 项新增测试通过；分析 notebook 的 15 个代码单元全部执行、15 张图完成，无 stderr。432 组 panorama/mask/crop 与保存矩阵、CSV 库存一致。原有 3,692 个文件逐一 SHA-256 校验未变，详见 `delivery_audit.json`。',
      '',
      '主分析见 `PART2_RESULTS_ANALYSIS.ipynb` 或 `.html`；复现与手机照片用法见项目 `docs/PART2_IMPLEMENTATION.md`。本节额外边反例属于正式运行之后的只读分析，由 `tools/analyze_part2_case_study.py` 生成，未修改正式实验 CSV、模型、参数或主图解。','']
    targets[3].write_text('\n'.join(report),encoding='utf-8')
    assert all(digest_file(ROOT/path)==sha for path,sha in identities.items())
    write_json(targets[2],{'analysis':'post-hoc unused-edge consistency case study; not ground truth',
      'formal_csv_sha256':identities,'analysis_script_sha256':digest_file(__file__),
      'formal_csv_unchanged':True,'compatibility_threshold_px':3.,
      'compatibility_reference':'same saved main graph, NOT independent GT'})
    print(base.drop(columns='matches_directory').to_string(index=False))
    print('Post-hoc explanation:',targets[3])


if __name__=='__main__':main()
