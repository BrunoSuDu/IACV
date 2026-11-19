"""Meaningful contracts: inventories, GT isolation, resize coordinates and output safety."""
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from part2_pipeline import configurations,load_scenes,PRIMARY_METHODS,read_colour_gray,slug
from experiments.protocol import check_output


class Part2ProtocolTests(unittest.TestCase):
    def test_five_primary_and_four_auxiliary_configurations(self):
        configs=configurations(PRIMARY_METHODS)
        self.assertEqual(sum(c.primary for c in configs),5)
        self.assertEqual(sum(not c.primary for c in configs),4)
        self.assertEqual(len({c.feature_source for c in configs if c.primary}),4)
        sp=[c for c in configs if c.feature_source=='superpoint']
        self.assertEqual({c.strategy for c in sp},{'lightglue','superglue','crosscheck'})

    def test_default_inventory_matches_design(self):
        scenes,_=load_scenes()
        self.assertEqual(len(scenes),5)
        self.assertEqual(sum(len(s['references']) for s in scenes),6)
        self.assertEqual(5*4*sum(len(s['references']) for s in scenes),120)
        triple=next(s for s in scenes if len(s['images'])==3)
        self.assertEqual(triple['references'],[1,0])
        self.assertEqual(triple['diagnostic_edges'],[[2,0]])

    def test_invalid_methods_and_scene_ids_fail(self):
        with self.assertRaises(ValueError):configurations(['sift','sift'])
        with self.assertRaises(ValueError):slug('../overwrite')
        with self.assertRaises(ValueError):load_scenes(selected=['not_a_scene'])

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'output';target.mkdir();(target/'keep.txt').write_text('original')
            with self.assertRaises(FileExistsError):check_output(target)
            self.assertEqual((target/'keep.txt').read_text(),'original')
        with self.assertRaises(ValueError):check_output(ROOT/'data')

    def test_resize_records_pixel_centre_mapping(self):
        colour=np.zeros((10,20,3),np.uint8)
        with patch('part2_pipeline.load_image',return_value=(colour,np.zeros((10,20),np.uint8))):
            image,gray,scale,original=read_colour_gray('dummy',10)
        self.assertEqual(image.shape,(5,10,3));self.assertEqual(original,(10,20))
        np.testing.assert_allclose(scale,[[.5,0,-.25],[0,.5,-.25],[0,0,1]])

    def test_gt_does_not_enter_estimator_contract(self):
        from inspect import signature
        from homography import estimate_homography
        self.assertNotIn('ground_truth',signature(estimate_homography).parameters)


if __name__=='__main__':unittest.main()
