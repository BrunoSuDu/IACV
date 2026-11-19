"""Reproduce Part 2 on supplied data, or use --images for optional phone photos."""
from pathlib import Path
import argparse
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))

from part2_pipeline import (Part2Experiment, PRIMARY_METHODS, DEFAULT_MANIFEST,
                            load_scenes, configurations, validate_options)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/part2-v1')
    parser.add_argument('--manifest',type=Path,default=DEFAULT_MANIFEST)
    parser.add_argument('--images',type=Path,nargs='+')
    parser.add_argument('--scene-id',default='custom')
    parser.add_argument('--scenes',nargs='+')
    parser.add_argument('--methods',nargs='+',choices=PRIMARY_METHODS,default=PRIMARY_METHODS)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--thresholds',nargs='+',type=float,default=[1.,2.,3.,5.])
    parser.add_argument('--blends',nargs='+',choices=['average','feather'],default=['average','feather'])
    parser.add_argument('--max-keypoints',type=int,default=2048)
    parser.add_argument('--warmup',type=int,default=2)
    parser.add_argument('--repetitions',type=int,default=5)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--ratio',type=float,default=.8)
    parser.add_argument('--correctness-threshold',type=float,default=3.)
    parser.add_argument('--ransac-max-iters',type=int,default=5000)
    parser.add_argument('--ransac-confidence',type=float,default=.995)
    parser.add_argument('--max-canvas-pixels',type=int,default=40_000_000)
    parser.add_argument('--max-canvas-side',type=int,default=12_000)
    parser.add_argument('--resize-long-edge',type=int,default=0)
    parser.add_argument('--no-controls',action='store_true')
    parser.add_argument('--skip-latency',action='store_true',help='Diagnostic runs only; omit fresh end-to-end measurements')
    parser.add_argument('--only',choices=['all','experiments','report'],default='all')
    args=parser.parse_args()
    if args.only=='report':
        from experiments.report_part2 import build_report
        build_report(args.output)
        return
    validate_options(args)
    from experiments.protocol import check_output
    check_output(args.output)
    scenes,selection=load_scenes(args.manifest,args.scenes,args.images,args.scene_id)
    configs=configurations(args.methods,not args.no_controls)
    if any(config.feature_source=='superpoint' for config in configs):
        import torch
        if args.device=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; explicitly choose --device cpu')
        from learned_features import verify_pinned_installation,require_checkpoint
        verify_pinned_installation();require_checkpoint('superpoint')
        if 'superpoint_lightglue' in args.methods:require_checkpoint('superpoint_lightglue')
        if 'superpoint_superglue' in args.methods:
            from superglue_adapter import require_official_files
            require_official_files()
    import cv2,numpy as np
    cv2.setNumThreads(args.threads);cv2.setRNGSeed(args.seed);np.random.seed(args.seed)
    # JSON metadata uses strings for filesystem arguments.
    for key in ('output','manifest'):setattr(args,key,str(getattr(args,key).resolve()))
    if args.images:args.images=[str(path.resolve()) for path in args.images]
    experiment=Part2Experiment(args,scenes,configs,selection)
    experiment.run()
    if args.only=='all':
        from experiments.report_part2 import build_report
        build_report(args.output)


if __name__=='__main__':
    main()
