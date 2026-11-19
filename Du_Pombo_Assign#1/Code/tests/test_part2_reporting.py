"""Reject scientific reporting errors before charts can hide them."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from experiments.report_part2 import validate_results


class Part2ReportingTests(unittest.TestCase):
    def fixture(self,directory):
        configs=['superpoint_lightglue/lightglue','superpoint/bf_crosscheck']
        metadata={'run_id':'test-run','protocol':'part2-v1',
          'primary_configs':configs[:1],'auxiliary_configs':configs[1:],
          'options':{'thresholds':[3.],'blends':['average']},
          'scenes':[{'id':'scene','references':[1]}],'inputs_sha256':{}}
        complete={'run_id':'test-run','protocol':'part2-v1','run_records':2,
                  'edge_records':2,'feature_records':2,'latency_records':0}
        for name,document in [('metadata',metadata),('complete',complete)]:
            (directory/(name+'.json')).write_text(json.dumps(document),encoding='utf-8')
        runs=pd.DataFrame([{'run_id':'test-run','scene':'scene','config':c,
          'ransac_threshold_px':3.,'reference':1,'blend':'average',
          'panorama_success':False,'failure_reason':'canvas_limit'} for c in configs])
        edges=pd.DataFrame([{'run_id':'test-run','config':c,'source_image':'a','target_image':'b',
          'ransac_threshold_px':3.,'feature_source':'superpoint',
          'feature_sha256_image1':'same-a','feature_sha256_image2':'same-b',
          'extraction_id_image1':'extraction-a','extraction_id_image2':'extraction-b',
          'has_ground_truth':False,'n_features':20.,'n_putative':10.,'n_correct':np.nan,
          'n_correspondences':np.nan,'pmr':.5,'precision':np.nan,'recall':np.nan,
          'matching_score':np.nan,'homography_error_px':np.nan} for c in configs])
        features=pd.DataFrame([{'run_id':'test-run','extraction_id':name}
                               for name in ['extraction-a','extraction-b']])
        return {'part2_runs.csv':runs,'part2_edges.csv':edges,'part2_features.csv':features}

    def validate(self,directory,frames):
        with patch('experiments.report_part2.pd.read_csv',side_effect=lambda path:frames[Path(path).name].copy()):
            return validate_results(directory)

    def test_failed_runs_are_complete_records_with_undefined_gt(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);frames=self.fixture(directory)
            _,_,runs,edges,_,_=self.validate(directory,frames)
            self.assertEqual(len(runs),2)
            self.assertFalse(runs.panorama_success.any())
            self.assertTrue(edges.precision.isna().all())

    def test_duplicate_panorama_is_not_accepted_as_complete_inventory(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);frames=self.fixture(directory)
            frames['part2_runs.csv']=pd.concat([frames['part2_runs.csv'],frames['part2_runs.csv'].iloc[:1]])
            with self.assertRaisesRegex(ValueError,'panorama inventory'):
                self.validate(directory,frames)

    def test_no_gt_precision_cannot_be_filled_with_a_number(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);frames=self.fixture(directory)
            frames['part2_edges.csv'].loc[0,'precision']=.8
            with self.assertRaisesRegex(ValueError,'GT metrics fabricated'):
                self.validate(directory,frames)

    def test_matcher_control_cannot_silently_reextract_features(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);frames=self.fixture(directory)
            frames['part2_edges.csv'].loc[1,'extraction_id_image1']='different-extraction'
            with self.assertRaisesRegex(ValueError,'not shared'):
                self.validate(directory,frames)

    def test_gt_score_denominator_must_be_feature_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);frames=self.fixture(directory)
            edges=frames['part2_edges.csv']
            edges['has_ground_truth']=True
            edges['n_correct']=8.;edges['n_correspondences']=10.
            edges['precision']=.8;edges['recall']=.8;edges['matching_score']=.4
            edges['homography_error_px']=1.
            self.validate(directory,frames)
            edges.loc[0,'matching_score']=.8
            with self.assertRaisesRegex(ValueError,'Incorrect matching_score'):
                self.validate(directory,frames)

    def test_failure_cannot_disappear_without_an_explanation(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);frames=self.fixture(directory)
            frames['part2_runs.csv'].loc[0,'failure_reason']=''
            with self.assertRaisesRegex(ValueError,'Missing failure reason'):
                self.validate(directory,frames)


if __name__=='__main__':unittest.main()
