"""Tests for background decoding."""

import sys
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roundabout.video import read_ahead


class FakeCapture:
    """Frames hold their own index. Reading past `length` fails, like a truncated file."""

    def __init__(self, length):
        self.length, self.position, self.reads = length, 0, 0

    def set(self, _, value):
        self.position = int(value)

    def read(self):
        if self.position >= self.length:
            return False, None
        self.position += 1
        self.reads += 1
        return True, np.full((2, 2), self.position - 1)


class ReadAheadTests(unittest.TestCase):
    def test_every_frame_once_in_order(self):
        with closing(read_ahead(FakeCapture(50), 7, 40, depth=3)) as frames:
            got = [(f, int(img[0, 0])) for f, img in frames]
        self.assertEqual(got, [(f, f) for f in range(7, 40)])

    def test_decode_failure_reaches_the_consumer(self):
        seen = []
        with self.assertRaisesRegex(IOError, "decode failed at 5"):
            with closing(read_ahead(FakeCapture(5), 0, 10)) as frames:
                seen.extend(f for f, _ in frames)
        self.assertEqual(seen, [0, 1, 2, 3, 4])

    def test_early_close_stops_decoding(self):
        cap = FakeCapture(1000)
        with closing(read_ahead(cap, 0, 1000, depth=4)) as frames:
            next(frames)
        reads = cap.reads
        self.assertLess(reads, 10)
        # The thread has ended, so the capture can be reused straight away.
        with closing(read_ahead(cap, 20, 23)) as frames:
            self.assertEqual([f for f, _ in frames], [20, 21, 22])


if __name__ == "__main__":
    unittest.main()
