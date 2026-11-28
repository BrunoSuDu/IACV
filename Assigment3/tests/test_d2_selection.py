import unittest

from experiments.d2_resolution_sweep import pareto_front


def row(detector, size, ap, gpu=None, cpu=None):
    return {"detector": detector, "input_size": size, "medium_ap": ap, "gpu_median_ms": gpu, "cpu_median_ms": cpu}


class ParetoFrontTest(unittest.TestCase):
    def test_drops_configuration_that_is_slower_and_less_accurate(self):
        fast_good = row("scrfd_10g", 480, 0.92, gpu=6.5)
        slow_worse = row("scrfd_500m", 640, 0.88, gpu=6.7)
        best = row("scrfd_10g", 640, 0.93, gpu=10.4)
        front = pareto_front([best, slow_worse, fast_good], "gpu_median_ms")
        self.assertEqual(front, [fast_good, best])

    def test_skips_rows_without_the_latency_and_keeps_ties_once_each(self):
        cpu_only = row("yunet", 640, 0.84, cpu=9.6)
        a = row("scrfd_500m", 480, 0.85, gpu=4.6)
        same = row("scrfd_500m", 320, 0.85, gpu=4.6)
        front = pareto_front([cpu_only, a, same], "gpu_median_ms")
        self.assertEqual(front, [a, same])


if __name__ == "__main__":
    unittest.main()
