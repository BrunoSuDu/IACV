import unittest

from experiments.prep_expression_data import Sample, remove_overlaps


def image(path: str, sha1: str, phash: int, *, dataset: str = "affectnet", split: str = "test") -> Sample:
    return Sample(dataset, path, split, f"package_{split}", "0", "anger", sha1, phash)


class ExpressionSplitsTests(unittest.TestCase):
    def test_cross_partition_copies_keep_the_reserved_partition(self):
        test = image("test/0/test.jpg", "test", 0)
        same_split = image("test/0/copy.jpg", "test", 0)
        cross = image("Angry/cross.jpg", "cross", 0xFFFF, dataset="btfer")
        val = image("val/0/val.jpg", "val", 0xFFFF0000, split="validation")
        train = image("train/0/unique.jpg", "train", 0xFFFF00000000, split="train")
        duplicate_test = image("Angry/test.jpg", "test", 0, dataset="btfer")
        duplicate_cross = image("val/0/cross.jpg", "near-cross", 0xFFFE, split="validation")
        duplicate_val = image("train/0/val.jpg", "val", 0xFFFF0000, split="train")

        kept, excluded = remove_overlaps([
            [test, same_split], [duplicate_test, cross], [duplicate_cross, val], [duplicate_val, train],
        ])
        self.assertEqual(kept, [[test, same_split], [cross], [val], [train]])
        self.assertEqual(
            [(item.sample, item.reason, item.match) for item in excluded],
            [(duplicate_test, "exact_duplicate", test),
             (duplicate_cross, "perceptual_duplicate", cross),
             (duplicate_val, "exact_duplicate", val)],
        )

    def test_training_is_compared_to_higher_priority_source_images(self):
        test = image("test/0/test.jpg", "test", 0)
        cross = image("Angry/cross.jpg", "cross", 0b00001111, dataset="btfer")
        train = image("train/0/train.jpg", "train", 0b11111111, split="train")
        kept, excluded = remove_overlaps([[test], [cross], [train]])
        self.assertEqual(kept, [[test], [], []])
        self.assertEqual([item.match for item in excluded], [test, cross])
