"""Exact and perceptual duplicate matching for dataset splits."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from typing import Generic, TypeVar

import cv2
import numpy as np

HAMMING_DISTANCE = 4
_BAND_WIDTH = 13

T = TypeVar("T")


def perceptual_hash(data: bytes) -> int | None:
    if not data:
        return None
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    canvas = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coefficients = cv2.dct(canvas)[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(coefficients > np.median(coefficients)).tobytes(), "big")


def hash_bands(value: int) -> Iterator[tuple[int, int]]:
    # Five bands guarantee a shared band at Hamming distance at most four.
    mask = (1 << _BAND_WIDTH) - 1
    for index in range(HAMMING_DISTANCE + 1):
        yield index, (value >> (index * _BAND_WIDTH)) & mask


class DuplicateIndex(Generic[T]):
    def __init__(self) -> None:
        self.exact: dict[str, T] = {}
        self.bands: dict[tuple[int, int], list[tuple[int, T]]] = defaultdict(list)

    def match(self, sha1: str, phash: int | None) -> tuple[T, str] | None:
        if sha1 in self.exact:
            return self.exact[sha1], "exact_duplicate"
        if phash is not None:
            for band in hash_bands(phash):
                for other_hash, sample in self.bands.get(band, ()):
                    if (phash ^ other_hash).bit_count() <= HAMMING_DISTANCE:
                        return sample, "perceptual_duplicate"
        return None

    def add(self, sha1: str, phash: int | None, sample: T) -> None:
        self.exact.setdefault(sha1, sample)
        if phash is not None:
            for band in hash_bands(phash):
                self.bands[band].append((phash, sample))
