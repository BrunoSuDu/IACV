"""Part 2 experiment orchestration: saved features, raw matching, RANSAC and panoramas.

No GT or annotation enters feature extraction, matching, robust estimation or blending.
Existing Part 1 implementations/checkpoints are imported, never rewritten.
"""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import gc
import hashlib
import json
import platform
import re
import uuid

import cv2
import numpy as np
import pandas as pd
import scipy

from classical_pipeline import extract_classical_features, match_classical_features
from evaluation import evaluate_feature_matching, load_homography
from feature_masks import feature_fingerprint
from features import CONFIGS, descriptor_statistics
from homography import estimate_homography, homography_accuracy
from image_io import load_image
from stitching import (StitchingFailure, compose_to_reference, plan_canvas, warp_images,
                       composite, overlap_metrics, project_points, boundary_jump)
from timing import measure

ROOT = Path(__file__).resolve().parents[1]
PRIMARY_METHODS = ['sift', 'orb', 'fast_freak', 'superpoint_lightglue', 'superpoint_superglue']
DEFAULT_MANIFEST = ROOT / 'configs/part2_scenes.json'


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def source_identity():
    digest = hashlib.sha256()
    paths = sorted((ROOT/'src').rglob('*.py')) + [ROOT/'run_part2.py', ROOT/'configs/part2_scenes.json']
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION, 5])
    if not success:
        raise RuntimeError(f'Cannot encode {path}')
    encoded.tofile(str(path))


def slug(value):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', value):
        raise ValueError(f'Unsafe scene ID: {value}')
    return value


def default_graph(count):
    if count == 3:
        return [[0, 1], [2, 1]]
    return [[i, i+1] for i in range(count-1)]


def load_scenes(manifest=DEFAULT_MANIFEST, selected=None, images=None, scene_id='custom'):
    if images:
        count = len(images)
        scenes = [{'id': slug(scene_id), 'dataset': 'custom', 'sequence': slug(scene_id),
                   'images': [str(Path(path).resolve()) for path in images],
                   'edges': default_graph(count),
                   'references': [count//2, 0] if count > 2 else [1]}]
        selection = 'Explicit user-supplied images; same graph/parameters for all configurations'
    else:
        document = json.loads(Path(manifest).read_text(encoding='utf-8'))
        if document.get('protocol') != 'part2-v1':
            raise ValueError('Unsupported scene manifest protocol')
        scenes = document['scenes']
        selection = document.get('selection', '')
    if selected:
        missing = set(selected)-{scene['id'] for scene in scenes}
        if missing:
            raise ValueError(f'Unknown scenes: {sorted(missing)}')
        scenes = [scene for scene in scenes if scene['id'] in selected]
    if not scenes or len({scene['id'] for scene in scenes}) != len(scenes):
        raise ValueError('Require unique nonempty scenes')
    for scene in scenes:
        slug(scene['id'])
        scene.setdefault('dataset', 'custom')
        scene.setdefault('sequence', scene['id'])
        scene['images'] = [str((ROOT / path).resolve()) for path in scene['images']]
        count = len(scene['images'])
        if count < 2 or count > 32 or len(set(scene['images'])) != count:
            raise ValueError('Each scene requires 2 to 32 distinct input images')
        if not scene.get('edges') or len({tuple(e) for e in scene['edges']}) != len(scene['edges']):
            raise ValueError('Require unique graph edges')
        # Validate connectivity and references before any outputs are reserved.
        for reference in scene['references']:
            compose_to_reference(count, {tuple(e): np.eye(3) for e in scene['edges']}, reference)
        if len(set(scene['references'])) != len(scene['references']):
            raise ValueError('Duplicate references')
        for path in scene['images']:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        for edge in scene.get('diagnostic_edges', []):
            source, target = edge
            if source == target or not (0 <= source < count and 0 <= target < count):
                raise ValueError('Invalid independent diagnostic edge')
        for entry in scene.get('ground_truth', []):
            entry['path'] = str((ROOT / entry['path']).resolve())
            load_homography(entry['path'])
            if tuple((entry['source'],entry['target'])) not in map(tuple,scene['edges']):
                raise ValueError('GT edge must correspond to an estimated edge')
        if scene.get('evaluation_points'):
            scene['evaluation_points'] = str((ROOT / scene['evaluation_points']).resolve())
            annotations = json.loads(Path(scene['evaluation_points']).read_text(encoding='utf-8'))
            for entry in annotations:
                if not (0 <= entry['source'] < count and 0 <= entry['target'] < count):
                    raise ValueError('Invalid annotation image indices')
                a=np.asarray(entry['points_source'],float);b=np.asarray(entry['points_target'],float)
                if a.ndim != 2 or a.shape[1] != 2 or a.shape != b.shape or not np.isfinite([a,b]).all():
                    raise ValueError('Invalid independent evaluation coordinates')
                if not entry.get('provenance'):
                    raise ValueError('Independent annotations require provenance')
    return scenes, selection


@dataclass(frozen=True)
class RunConfig:
    method: str
    strategy: str
    primary: bool

    @property
    def name(self):
        return self.method + '/' + ('bf_'+self.strategy if self.strategy in ('ratio','crosscheck') else self.strategy)

    @property
    def directory(self):
        return self.name.replace('/', '__')

    @property
    def feature_source(self):
        return 'superpoint' if self.method.startswith('superpoint') else self.method


def configurations(methods, controls=True):
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(PRIMARY_METHODS):
        raise ValueError('Select unique Part 2 primary methods')
    result=[]
    for method in methods:
        matcher=CONFIGS[method].matcher
        result.append(RunConfig(method, 'crosscheck' if matcher=='bf' else matcher, True))
    if controls:
        result += [RunConfig(method,'ratio',False) for method in ('sift','orb','fast_freak') if method in methods]
        if any(method.startswith('superpoint') for method in methods):
            result.append(RunConfig('superpoint','crosscheck',False))
    return result


def read_colour_gray(path, long_edge=0):
    colour,gray=load_image(path)
    original=colour.shape[:2]
    scale=np.eye(3)
    if long_edge and max(original)>long_edge:
        factor=long_edge/max(original)
        width,height=max(2,round(original[1]*factor)),max(2,round(original[0]*factor))
        colour=cv2.resize(colour,(width,height),interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(colour,cv2.COLOR_BGR2GRAY)
        sx,sy=width/original[1],height/original[0]
        scale=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]],float)
    return colour,gray,scale,original


def keypoint_array(points):
    return np.asarray([[*p.pt,p.size,p.angle,p.response,p.octave,p.class_id] for p in points],float).reshape(-1,7)


class Part2Experiment:
    def __init__(self, options, scenes, configs, selection):
        self.options=options;self.scenes=scenes;self.configs=configs;self.output=Path(options.output)
        self.run_id=uuid.uuid4().hex
        self.features={};self.feature_rows=[];self.matches={};self.edges={}
        self.edge_rows=[];self.run_rows=[];self.latency_rows=[];self.shared_rows=[]
        self.images={};self.pipeline=None
        paths={Path(path) for scene in scenes for path in scene['images']}
        paths.update(Path(entry['path']) for scene in scenes for entry in scene.get('ground_truth',[]))
        paths.update(Path(scene['evaluation_points']) for scene in scenes if scene.get('evaluation_points'))
        self.inputs={str(path):digest_file(path) for path in sorted(paths)}
        self.gt={}
        for scene in scenes:
            for entry in scene.get('ground_truth',[]):
                pair=(scene['images'][entry['source']],scene['images'][entry['target']])
                self.gt[pair]=load_homography(entry['path'])
        self.metadata={'protocol':'part2-v1','run_id':self.run_id,'code_sha256':source_identity(),
                       'scene_selection':selection,'scenes':scenes,'options':vars(options),
                       'inputs_sha256':self.inputs,'python':platform.python_version(),
                       'opencv':cv2.__version__,'numpy':np.__version__,'scipy':scipy.__version__,
                       'platform':platform.platform(),'primary_configs':[c.name for c in configs if c.primary],
                       'auxiliary_configs':[c.name for c in configs if not c.primary],
                       'source_parameters':'Unmodified Part 1 feature implementations/defaults; shared feature cap',
                       'timing':{'cached_request_wall_ms':'composition+canvas+warp+blend using cached extraction/matching/H; excludes evaluation and file saving',
                                 'estimated_uncached_stages_ms':'sum of separately measured mean stages; NOT measured end-to-end',
                                 'warm_e2e_ms':'actual fresh read/preprocess/extract/match/RANSAC/canvas/warp/blend; models already initialized; no feature/match cache; excludes evaluation and PNG/CSV saving',
                                 'first_request_ms':'first uncached call after matcher setup; extractor/process/OS may already be warm; not a hardware cold-start claim'},
                       'independent_diagnostic':'Keble c->a independently matched/estimated; its inliers evaluate the unused graph edge, NOT GT or independent manual annotations',
                       'mask_policy':'warp nearest valid mask intersect full bilinear coverage; colour intensity never used as validity',
                       'reference_comparison':'same estimated graph edges reused by inverse/composition; original colour images warped once'}
        for path in sorted({path for scene in scenes for path in scene['images']}):
            self.images[path]=read_colour_gray(path,options.resize_long_edge)

    def extract(self, path, family, pipeline=None, warmup=None, repetitions=None):
        gray=self.images[path][1]
        warmup=self.options.warmup if warmup is None else warmup
        repetitions=self.options.repetitions if repetitions is None else repetitions
        if family=='superpoint':
            return pipeline.extract(gray,warmup,repetitions)
        return extract_classical_features(gray,CONFIGS[family],warmup,repetitions,self.options.max_keypoints)

    def cache_features(self,family):
        for path in self.images:
            f=self.extract(path,family,self.pipeline)
            feature_id=f'{self.run_id}:{family}:{self.inputs[path]}'
            fingerprint=feature_fingerprint(f)
            target=self.output/'features'/f'{family}__{self.inputs[path][:16]}.npz'
            target.parent.mkdir(parents=True,exist_ok=True)
            arrays={'keypoints':keypoint_array(f.keypoints),'detected_keypoints':keypoint_array(f.detected_keypoints),'descriptors':f.descriptors}
            for name in ('keypoint_scores','image_size','scales','oris','native_indices'):
                if name in f.native:
                    value=f.native[name]
                    arrays[name]=value.detach().cpu().numpy() if hasattr(value,'detach') else value
            np.savez_compressed(target,**arrays)
            self.features[(family,path)]=(f,feature_id,fingerprint)
            self.feature_rows.append({'run_id':self.run_id,'feature_source':family,'image':path,
              'image_sha256':self.inputs[path],'extraction_id':feature_id,'feature_sha256':fingerprint,
              'features_file':str(target.relative_to(self.output)),'extraction_device':self.options.device if family=='superpoint' else 'cpu',
              **f.timings,**descriptor_statistics(f,1)})
            keypoints=self.images[path][0].copy()
            for point in f.keypoints:
                cv2.circle(keypoints,tuple(map(round,point.pt)),2,(60,240,60),1,cv2.LINE_AA)
            save_image(self.output/'keypoints'/f'{family}__{Path(path).stem}__{self.inputs[path][:8]}.png',keypoints)

    def match(self, config, first, second, warmup=None, repetitions=None):
        warmup=self.options.warmup if warmup is None else warmup
        repetitions=self.options.repetitions if repetitions is None else repetitions
        if config.strategy in ('lightglue','superglue'):
            return self.pipeline.match(first,second,self.options.ratio,warmup,repetitions,config.strategy)
        return match_classical_features(first,second,CONFIGS[config.method],self.options.ratio,warmup,repetitions,config.strategy)

    def cached_match(self,config,source,target):
        key=(config.name,source,target)
        if key not in self.matches:
            first=self.features[(config.feature_source,source)][0]
            second=self.features[(config.feature_source,target)][0]
            self.matches[key]=self.match(config,first,second)
        return self.matches[key]

    def estimate(self,first,second,matches,threshold):
        return estimate_homography(first.keypoints,second.keypoints,matches,threshold,
             self.options.seed,self.options.ransac_max_iters,self.options.ransac_confidence)

    def cached_edge(self,config,source,target,threshold,diagnostic=False):
        key=(config.name,source,target,float(threshold))
        if key in self.edges:
            return self.edges[key]
        first,id1,hash1=self.features[(config.feature_source,source)]
        second,id2,hash2=self.features[(config.feature_source,target)]
        matches,matching_times=self.cached_match(config,source,target)
        result,ransac_ms,ransac_std=measure(lambda:self.estimate(first,second,matches,threshold),
                                            self.options.warmup,self.options.repetitions)
        matrix,inliers,metrics=result
        edge_id=hashlib.sha256((source+'\0'+target).encode()).hexdigest()[:12]
        relative=Path('edges')/config.directory/f'{edge_id}__{threshold:g}px.npz'
        file=self.output/relative;file.parent.mkdir(parents=True,exist_ok=True)
        inlier_pairs={(m.queryIdx,m.trainIdx) for m in inliers}
        indices=np.array([[m.queryIdx,m.trainIdx] for m in matches],np.int64).reshape(-1,2)
        ground_truth=self.gt.get((source,target))
        if ground_truth is not None:
            ground_truth=self.images[target][2]@ground_truth@np.linalg.inv(self.images[source][2])
        np.savez_compressed(file,indices=indices,distances=np.array([m.distance for m in matches]),
          inliers=np.array([(m.queryIdx,m.trainIdx) in inlier_pairs for m in matches],bool),
          H=np.full((3,3),np.nan) if matrix is None else matrix,
          H_gt=np.full((3,3),np.nan) if ground_truth is None else ground_truth)
        row={'run_id':self.run_id,'config':config.name,'is_primary':config.primary,'method':config.method,
           'matching_strategy':'bf_'+config.strategy if config.strategy in ('ratio','crosscheck') else config.strategy,
           'feature_source':config.feature_source,'edge_id':edge_id,'source_image':source,'target_image':target,
           'diagnostic_only':diagnostic,'ransac_threshold_px':threshold,'raw_putative_matches':len(matches),
           'ransac_ms':ransac_ms,'ransac_std_ms':ransac_std,'has_ground_truth':ground_truth is not None,
           'homography_error_px':homography_accuracy(matrix,ground_truth,self.images[source][0].shape) if ground_truth is not None else np.nan,
           'H_est':json.dumps(matrix.tolist()) if matrix is not None else None,
           'H_gt':json.dumps(ground_truth.tolist()) if ground_truth is not None else None,
           'edge_file':relative.as_posix(),'feature_sha256_image1':hash1,'feature_sha256_image2':hash2,
           'extraction_id_image1':id1,'extraction_id_image2':id2,
           'extraction_device':self.options.device if config.feature_source=='superpoint' else 'cpu',
           'matching_device':self.options.device if config.strategy in ('lightglue','superglue') else 'cpu',
           'ratio_threshold':self.options.ratio if config.strategy=='ratio' else np.nan,
           **metrics,**matching_times,**descriptor_statistics(first,1),**descriptor_statistics(second,2)}
        for name in ('n_features','n_putative','n_correct','n_incorrect','n_correspondences',
                     'pmr','precision','matching_score','recall','repeatability','detector_repeatability'):
            row[name]=np.nan
        selections={'raw':matches,'inliers':inliers}
        if ground_truth is not None:
            evaluation,evaluated,correct,incorrect,_=evaluate_feature_matching(first.keypoints,second.keypoints,matches,
                                                       ground_truth,self.images[target][0].shape,self.options.correctness_threshold)
            row.update(evaluation)
            detector_eval=evaluate_feature_matching(first.detected_keypoints,second.detected_keypoints,[],
                           ground_truth,self.images[target][0].shape,self.options.correctness_threshold)[0]
            row['detector_repeatability']=detector_eval['repeatability']
            selections.update({'correct':correct,'incorrect':incorrect})
        row['accuracy_3px']=float(metrics['homography_success'] and row['homography_error_px']<=3) if ground_truth is not None else np.nan
        row['accuracy_5px']=float(metrics['homography_success'] and row['homography_error_px']<=5) if ground_truth is not None else np.nan
        visual=self.output/'matches'/config.directory/f'{edge_id}__{threshold:g}px'
        if config.primary:
            for name,selected in selections.items():
                if name=='raw' and threshold!=3:continue
                if name in ('correct','incorrect') and threshold!=3:continue
                value=cv2.drawMatches(self.images[source][0],first.keypoints,self.images[target][0],second.keypoints,
                    sorted(selected,key=lambda m:m.distance)[:100],None,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
                header=np.full((42,value.shape[1],3),255,np.uint8)
                cv2.putText(header,f'{config.name}: {name}, {len(selected)} total; up to 100 shown; RANSAC {threshold:g}px',
                            (8,27),cv2.FONT_HERSHEY_SIMPLEX,.55,(30,30,30),1,cv2.LINE_AA)
                save_image(visual/(name+'.png'),np.vstack([header,value]))
        row['matches_directory']=str(visual.relative_to(self.output))
        self.edge_rows.append(row)
        self.edges[key]=(matrix,inliers,row)
        return self.edges[key]

    def fresh_panorama(self,config,scene,threshold,reference):
        """One real request, with fresh I/O/extraction/matching and initialized models."""
        images=[read_colour_gray(path,self.options.resize_long_edge) for path in scene['images']]
        features=[]
        for colour,gray,_,_ in images:
            if config.feature_source=='superpoint':f=self.pipeline.extract(gray,0,1)
            else:f=extract_classical_features(gray,CONFIGS[config.method],0,1,self.options.max_keypoints)
            features.append(f)
        edges={}
        for source,target in scene['edges']:
            matches,_=self.match(config,features[source],features[target],0,1)
            matrix,_,metrics=self.estimate(features[source],features[target],matches,threshold)
            if matrix is None:raise StitchingFailure('edge_'+metrics['homography_failure_reason'])
            edges[(source,target)]=matrix
        transforms=compose_to_reference(len(images),edges,reference)
        plan=plan_canvas([image[0].shape for image in images],transforms,self.options.max_canvas_pixels,self.options.max_canvas_side)
        warped,masks=warp_images([image[0] for image in images],plan)
        panorama,valid=composite(warped,masks,'average')
        if not (np.sum(np.stack(masks),axis=0)>1).any():raise StitchingFailure('no_overlap')
        return panorama

    def measure_latency(self,config,scene,setup_ms,extractor_setup_ms):
        sync=self.pipeline.synchronize if self.pipeline is not None else None
        reference=scene['references'][0]
        if sync:sync()
        start=perf_counter()
        row={'run_id':self.run_id,'config':config.name,'scene':scene['id'],'dataset':scene['dataset'],
             'image_count':len(scene['images']),'reference':reference,'ransac_threshold_px':3.,'blend':'average',
             'matcher_setup_ms':setup_ms,'shared_extractor_setup_ms':extractor_setup_ms,
             'device':self.options.device if config.feature_source=='superpoint' else 'cpu',
             'warm_e2e_ms':np.nan,'warm_e2e_std_ms':np.nan,'first_request_ms':np.nan,
             'success':False,'failure_reason':''}
        try:
            self.fresh_panorama(config,scene,3.,reference)
            if sync:sync()
            row['first_request_ms']=(perf_counter()-start)*1000
            _,mean,std=measure(lambda:self.fresh_panorama(config,scene,3.,reference),
                                self.options.warmup,self.options.repetitions,sync)
            row.update(warm_e2e_ms=mean,warm_e2e_std_ms=std,success=True)
        except StitchingFailure as error:
            row['first_request_ms']=(perf_counter()-start)*1000
            row['failure_reason']=error.reason
        self.latency_rows.append(row)

    def render(self,config,scene,threshold,reference):
        paths=scene['images'];images=[self.images[path][0] for path in paths]
        required=[self.cached_edge(config,paths[a],paths[b],threshold) for a,b in scene['edges']]
        template={'run_id':self.run_id,'scene':scene['id'],'dataset':scene['dataset'],'sequence':scene['sequence'],
          'config':config.name,'is_primary':config.primary,'image_count':len(paths),'reference':reference,
          'ransac_threshold_px':threshold,'homography_success':all(edge[0] is not None for edge in required),
          'raw_putative_matches':sum(edge[2]['raw_putative_matches'] for edge in required),
          'ransac_inliers':sum(edge[2]['ransac_inliers'] for edge in required),
          'extraction_device':self.options.device if config.feature_source=='superpoint' else 'cpu',
          'matching_device':self.options.device if config.strategy in ('lightglue','superglue') else 'cpu',
          'input_images':json.dumps(paths),'max_canvas_pixels':self.options.max_canvas_pixels,
          'manual_error_px':np.nan,'manual_point_count':0,'independent_edge_residual_px':np.nan,
          'independent_edge_valid_count':0,'independent_edge_available':False,
          'estimated_uncached_stages_ms':np.nan,'panorama_file':None,'failure_reason':'',
          'canvas_width':np.nan,'canvas_height':np.nan,'canvas_efficiency':np.nan,'overlap_rgb_mae':np.nan}
        for name in ('composition_ms','canvas_ms','warp_ms','blend_ms','cached_request_wall_ms',
                     'extraction_ms','matching_ms','ransac_ms','descriptor_payload_bytes',
                     'blend_boundary_rgb_jump','blend_boundary_channel_count'):
            template[name]=np.nan
        template['crop_file']=None
        maps={}
        for edge,(source,target) in zip(required,scene['edges']):
            maps[(source,target)]=edge[0]
        if not template['homography_success']:
            reason='edge_'+next(edge[2]['homography_failure_reason'] for edge in required if edge[0] is None)
            for blend in self.options.blends:self.run_rows.append({**template,'blend':blend,'panorama_success':False,'failure_reason':reason})
            return
        start=perf_counter()
        try:
            t=perf_counter();transforms=compose_to_reference(len(paths),maps,reference);composition_ms=(perf_counter()-t)*1000
            t=perf_counter();plan=plan_canvas([image.shape for image in images],transforms,self.options.max_canvas_pixels,self.options.max_canvas_side);canvas_ms=(perf_counter()-t)*1000
            t=perf_counter();warped,masks=warp_images(images,plan);warp_ms=(perf_counter()-t)*1000
            if not (np.sum(np.stack(masks),axis=0)>1).any():raise StitchingFailure('no_overlap')
            preblend_ms=(perf_counter()-start)*1000
            overlap=overlap_metrics(warped,masks) # Evaluation is outside compute timing.
            template.update(canvas_width=plan.width,canvas_height=plan.height,canvas_bounds=json.dumps(plan.bounds),
                  H_to_reference=json.dumps([matrix.tolist() for matrix in transforms]),
                  canvas_translation=json.dumps(plan.translation.tolist()),composition_ms=composition_ms,
                  canvas_ms=canvas_ms,warp_ms=warp_ms,**overlap)
            if scene.get('evaluation_points'):
                annotations=json.loads(Path(scene['evaluation_points']).read_text(encoding='utf-8'))
                errors=[]
                for entry in annotations:
                    source,target=entry['source'],entry['target']
                    a=project_points(entry['points_source'],self.images[paths[source]][2])
                    b=project_points(entry['points_target'],self.images[paths[target]][2])
                    errors.extend(np.linalg.norm(project_points(a,transforms[source])-project_points(b,transforms[target]),axis=1))
                finite=np.asarray(errors)[np.isfinite(errors)]
                template.update(manual_point_count=len(finite),manual_error_px=float(finite.mean()) if len(finite) else np.nan)
            for source,target in scene.get('diagnostic_edges',[]):
                independent=self.cached_edge(config,paths[source],paths[target],threshold,diagnostic=True)
                if independent[0] is not None and independent[1]:
                    first=self.features[(config.feature_source,paths[source])][0]
                    second=self.features[(config.feature_source,paths[target])][0]
                    chain=np.linalg.inv(transforms[target])@transforms[source]
                    points=np.array([first.keypoints[m.queryIdx].pt for m in independent[1]])
                    observed=np.array([second.keypoints[m.trainIdx].pt for m in independent[1]])
                    errors=np.linalg.norm(project_points(points,chain)-observed,axis=1)
                    finite=errors[np.isfinite(errors)]
                    template.update(independent_edge_available=bool(len(finite)),
                                    independent_edge_residual_px=float(finite.mean()) if len(finite) else np.nan,
                                    independent_edge_valid_count=len(finite))
            extraction_ms=0.
            descriptor_bytes=0
            for path in paths:
                features=self.features[(config.feature_source,path)][0]
                timings=features.timings
                extraction_ms += timings['joint_extraction_ms'] if np.isfinite(timings['joint_extraction_ms']) else timings['detection_ms']+timings['description_ms']
                descriptor_bytes += features.descriptors.nbytes
            template.update(extraction_ms=extraction_ms,matching_ms=sum(edge[2]['matching_ms'] for edge in required),
                            ransac_ms=sum(edge[2]['ransac_ms'] for edge in required),descriptor_payload_bytes=descriptor_bytes)
            for blend in self.options.blends:
                t=perf_counter();panorama,valid=composite(warped,masks,blend);blend_ms=(perf_counter()-t)*1000
                relative=Path('panoramas')/config.directory/scene['id']/f'ref{reference}'/f'{threshold:g}px'/f'{blend}.png'
                save_image(self.output/relative,panorama)
                save_image(self.output/relative.with_name(blend+'_valid.png'),valid.astype(np.uint8)*255)
                crop=scene.get('evaluation_crop',{})
                crop_index=crop.get('image_index',len(paths)//2)
                original=self.images[paths[crop_index]][3]
                rect=crop.get('rect',[original[1]//3,original[0]//3,max(1,original[1]//3),max(1,original[0]//3)])
                x,y,width,height=map(int,rect)
                # Map the final panorama back to a predeclared original-image ROI.
                # This compares the SAME physical area even when canvas/reference changes.
                crop_translation=np.array([[1,0,-x],[0,1,-y],[0,0,1]],float)
                original_to_canvas=plan.transforms[crop_index]@self.images[paths[crop_index]][2]
                crop_H=crop_translation@np.linalg.inv(original_to_canvas)
                crop_image=cv2.warpPerspective(panorama,crop_H,(width,height),flags=cv2.INTER_LINEAR)
                crop_relative=relative.with_name(blend+'_crop.png')
                save_image(self.output/crop_relative,crop_image)
                self.run_rows.append({**template,'blend':blend,'panorama_success':True,'panorama_file':relative.as_posix(),
                   'crop_file':crop_relative.as_posix(),'crop_image_index':crop_index,'crop_rect_original':json.dumps(rect),
                   **boundary_jump(panorama,masks),
                   'blend_ms':blend_ms,'cached_request_wall_ms':preblend_ms+blend_ms,
                   'estimated_uncached_stages_ms':extraction_ms+template['matching_ms']+template['ransac_ms']+composition_ms+canvas_ms+warp_ms+blend_ms})
        except StitchingFailure as error:
            for blend in self.options.blends:self.run_rows.append({**template,'blend':blend,'panorama_success':False,'failure_reason':error.reason})

    def save_progress(self):
        for filename,rows in [('part2_runs.csv',self.run_rows),('part2_edges.csv',self.edge_rows),
                             ('part2_features.csv',self.feature_rows),('part2_latency.csv',self.latency_rows)]:
            if rows:pd.DataFrame(rows).to_csv(self.output/filename,index=False,encoding='utf-8-sig')

    def run(self):
        from experiments.protocol import reserve_outputs
        reserve_outputs([self.output])
        write_json(self.output/'metadata.json',self.metadata)
        families=list(dict.fromkeys(config.feature_source for config in self.configs))
        for family in families:
            start=perf_counter()
            if family=='superpoint':
                from learned_features import LearnedPipeline
                self.pipeline=LearnedPipeline(CONFIGS['superpoint'],self.options.device,self.options.max_keypoints,seed=self.options.seed)
                import torch
                self.metadata['torch']=torch.__version__;self.metadata['cuda']=torch.version.cuda
                self.metadata['gpu']=torch.cuda.get_device_name(0) if self.options.device=='cuda' else None
            extractor_setup_ms=(perf_counter()-start)*1000
            print(f'Extracting {family}: {len(self.images)} unique images',flush=True)
            self.cache_features(family)
            for config in [config for config in self.configs if config.feature_source==family]:
                start=perf_counter()
                if config.strategy in ('lightglue','superglue'):
                    self.pipeline.ensure_matcher(config.strategy)
                    self.pipeline.save_manifest(self.output/'model_manifests',config.method)
                setup_ms=(perf_counter()-start)*1000
                if family=='superpoint' and self.options.device=='cuda':torch.cuda.reset_peak_memory_stats()
                print(f'Running {config.name} ({"primary" if config.primary else "auxiliary"})',flush=True)
                for scene in self.scenes:
                    if config.primary and 3. in self.options.thresholds and 'average' in self.options.blends and not self.options.skip_latency:
                        self.measure_latency(config,scene,setup_ms,extractor_setup_ms)
                    for threshold in self.options.thresholds:
                        for reference in scene['references']:self.render(config,scene,threshold,reference)
                    print(f'  {scene["id"]}: done; run rows={len(self.run_rows)}',flush=True)
                    self.save_progress()
                peak_allocated=peak_reserved=np.nan
                if family=='superpoint' and self.options.device=='cuda':
                    peak_allocated=torch.cuda.max_memory_allocated();peak_reserved=torch.cuda.max_memory_reserved()
                for row in self.run_rows:
                    if row['config']==config.name:
                        row.update(gpu_peak_allocated_bytes=peak_allocated,gpu_peak_reserved_bytes=peak_reserved)
                if family=='superpoint':
                    if config.strategy=='lightglue':self.pipeline.matcher=None
                    if config.strategy=='superglue':self.pipeline.superglue_matcher=None
                    gc.collect()
                    if self.options.device=='cuda':torch.cuda.empty_cache()
            if family=='superpoint':
                self.pipeline=None;gc.collect()
                if self.options.device=='cuda':torch.cuda.empty_cache()
        self.save_progress()
        frames=pd.DataFrame(self.edge_rows)
        checks=[]
        for (source,first,second),group in frames.groupby(['feature_source','source_image','target_image']):
            fields=['feature_sha256_image1','feature_sha256_image2','extraction_id_image1','extraction_id_image2']
            passed=all(group[field].nunique()==1 for field in fields)
            if not passed:raise ValueError('Matcher control has different feature identity')
            checks.append({'feature_source':source,'source_image':first,'target_image':second,
                           'configs':group.config.nunique(),'rows':len(group),'shared_features_and_extraction':passed})
        pd.DataFrame(checks).to_csv(self.output/'shared_feature_validation.csv',index=False)
        changed=[path for path,identity in self.inputs.items() if digest_file(path)!=identity]
        if changed:raise ValueError(f'Input changed during run: {changed}')
        expected=len(self.configs)*len(self.options.thresholds)*len(self.options.blends)*sum(len(scene['references']) for scene in self.scenes)
        frame=pd.DataFrame(self.run_rows)
        if len(frame)!=expected or frame.duplicated(['scene','config','ransac_threshold_px','reference','blend']).any():
            raise ValueError('Incomplete/duplicate Part 2 output inventory')
        self.metadata['expected_run_records']=expected
        self.metadata['gpu_peak_scope']='per configuration phase, includes resident shared extractor/features and actual inference; allocator reserved pool may be retained'
        write_json(self.output/'metadata.json',self.metadata)
        write_json(self.output/'complete.json',{'protocol':'part2-v1','run_id':self.run_id,'run_records':len(frame),
          'edge_records':len(self.edge_rows),'feature_records':len(self.feature_rows),'latency_records':len(self.latency_rows),
          'primary_records':int(frame.is_primary.sum()),'auxiliary_records':int((~frame.is_primary).sum()),
          'panorama_successes':int(frame.panorama_success.sum()),'input_hashes_unchanged':True})
        print(f'Part 2 complete: {len(frame)} runs, {int(frame.panorama_success.sum())} panoramas',flush=True)


def validate_options(options):
    if options.max_keypoints<1 or options.warmup<0 or options.repetitions<1 or options.threads<1:
        raise ValueError('Invalid cap/timing/thread parameters')
    if (not options.thresholds or len(set(options.thresholds))!=len(options.thresholds)
            or any(not np.isfinite(t) or t<=0 for t in options.thresholds)):
        raise ValueError('Require unique positive finite RANSAC thresholds')
    if not 0<options.ratio<1 or options.correctness_threshold<=0 or not 0<options.ransac_confidence<1 or options.ransac_max_iters<1:
        raise ValueError('Invalid matching/RANSAC parameters')
    if options.max_canvas_pixels<1 or options.max_canvas_side<2 or options.resize_long_edge<0:
        raise ValueError('Invalid canvas/resize limits')
    if not options.blends or len(set(options.blends))!=len(options.blends):
        raise ValueError('Require unique blends')
