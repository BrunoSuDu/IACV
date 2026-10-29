"""Colour panorama geometry and mask-aware compositing, independent of features/GT."""
from dataclasses import dataclass
from collections import deque

import cv2
import numpy as np


class StitchingFailure(ValueError):
    """An expected, reportable geometry/resource failure."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def checked_homography(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise StitchingFailure('invalid_homography')
    magnitude = np.max(np.abs(matrix))
    if magnitude == 0:
        raise StitchingFailure('singular_homography')
    matrix = matrix / magnitude
    if np.linalg.matrix_rank(matrix) != 3:
        raise StitchingFailure('singular_homography')
    denominator = matrix[2, 2]
    if abs(denominator) > 1e-12:
        matrix = matrix / denominator
    return matrix


def project_points(points, matrix):
    matrix = checked_homography(matrix)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    result = np.full((len(points), 2), np.nan)
    valid = np.abs(homogeneous[:, 2]) > 1e-12
    result[valid] = homogeneous[valid, :2] / homogeneous[valid, 2:3]
    return result


def compose_to_reference(image_count, edge_homographies, reference):
    """Edges are (source, target): H_source_to_target; reuse the same estimates."""
    if image_count < 2 or not 0 <= reference < image_count:
        raise ValueError('Invalid image count/reference')
    neighbours = {i: [] for i in range(image_count)}
    for (source, target), matrix in edge_homographies.items():
        if source == target or not (0 <= source < image_count and 0 <= target < image_count):
            raise ValueError('Invalid graph edge')
        matrix = checked_homography(matrix)
        # When target->reference is known, source->reference = target->reference @ H.
        neighbours[target].append((source, matrix))
        neighbours[source].append((target, checked_homography(np.linalg.inv(matrix))))
    maps = {reference: np.eye(3)}
    queue = deque([reference])
    while queue:
        target = queue.popleft()
        for source, source_to_target in neighbours[target]:
            if source not in maps:
                maps[source] = checked_homography(maps[target] @ source_to_target)
                queue.append(source)
    if len(maps) != image_count:
        raise StitchingFailure('disconnected_homography_graph')
    return [maps[i] for i in range(image_count)]


@dataclass
class CanvasPlan:
    width: int
    height: int
    translation: np.ndarray
    transforms: list
    bounds: list


def plan_canvas(shapes, transforms, max_pixels=40_000_000, max_side=12_000):
    """Bounds use pixel centres [0,w-1] / [0,h-1], inclusive integer canvas."""
    if len(shapes) != len(transforms) or not shapes:
        raise ValueError('Image shapes and transforms must align')
    projected = []
    checked = []
    for shape, matrix in zip(shapes, transforms):
        height, width = shape[:2]
        if height < 2 or width < 2:
            raise ValueError('Images must be at least 2x2')
        matrix = checked_homography(matrix)
        corners = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]], float)
        denominators = np.column_stack((corners, np.ones(4))) @ matrix[2]
        if (np.any(np.abs(denominators) <= 1e-12)
                or (denominators.min() < 0 < denominators.max())):
            raise StitchingFailure('projective_horizon_crosses_image')
        polygon = project_points(corners, matrix)
        if (not np.isfinite(polygon).all()
                or not cv2.isContourConvex(polygon.astype(np.float32))
                or abs(cv2.contourArea(polygon.astype(np.float32))) < 1e-6):
            raise StitchingFailure('degenerate_projected_image')
        projected.append(polygon)
        checked.append(matrix)
    points = np.concatenate(projected)
    lower, upper = np.floor(points.min(axis=0)), np.ceil(points.max(axis=0))
    size = upper - lower + 1
    if not np.isfinite(size).all() or np.any(size < 1):
        raise StitchingFailure('invalid_canvas')
    if np.any(size > max_side) or size[0] * size[1] > max_pixels:
        raise StitchingFailure('canvas_resource_limit')
    width, height = map(int, size)
    translation = np.array([[1, 0, -lower[0]], [0, 1, -lower[1]], [0, 0, 1]], float)
    return CanvasPlan(width, height, translation, [translation @ matrix for matrix in checked],
                      [*lower.tolist(), *upper.tolist()])


def warp_images(images, plan):
    warped, masks = [], []
    for image, transform in zip(images, plan.transforms):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('Expected uint8 BGR colour images')
        size = (plan.width, plan.height)
        value = cv2.warpPerspective(image, transform, size, flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        source_mask = np.ones(image.shape[:2], np.uint8)
        mask = cv2.warpPerspective(source_mask, transform, size, flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        # Exclude partial bilinear support at the outer border to avoid dark halos.
        coverage = cv2.warpPerspective(source_mask.astype(np.float32), transform, size,
                                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        mask &= coverage >= 1 - 1e-6
        warped.append(value)
        masks.append(mask)
    return warped, masks


def composite(warped, masks, blend='average'):
    if blend not in ('average', 'feather'):
        raise ValueError('Blend must be average or feather')
    if not warped or len(warped) != len(masks):
        raise ValueError('Warped images and masks must align')
    shape = masks[0].shape
    numerator = np.zeros((*shape, 3), np.float32)
    denominator = np.zeros(shape, np.float32)
    for image, mask in zip(warped, masks):
        if image.shape != (*shape, 3) or mask.shape != shape:
            raise ValueError('Warped arrays must have the same canvas')
        if blend == 'average':
            weights = mask.astype(np.float32)
        else:
            padded = np.pad(mask.astype(np.uint8), 1)
            weights = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
            weights *= mask
        numerator += image.astype(np.float32) * weights[:, :, None]
        denominator += weights
    valid = denominator > 0
    output = np.zeros_like(numerator)
    np.divide(numerator, denominator[:, :, None], out=output,
              where=valid[:, :, None])
    return np.rint(np.clip(output, 0, 255)).astype(np.uint8), valid


def overlap_metrics(warped, masks):
    counts = np.sum(np.stack(masks), axis=0)
    union = counts > 0
    overlap = counts > 1
    total_difference, channel_count = 0., 0
    for i in range(len(warped)):
        for j in range(i+1, len(warped)):
            region = masks[i] & masks[j]
            if region.any():
                total_difference += np.abs(warped[i][region].astype(float)
                                           - warped[j][region].astype(float)).sum()
                channel_count += int(region.sum()) * 3
    return {'valid_pixels': int(union.sum()), 'overlap_pixels': int(overlap.sum()),
            'canvas_efficiency': float(union.mean()),
            'overlap_fraction_of_valid': float(overlap.sum()/union.sum()) if union.any() else np.nan,
            'overlap_rgb_mae': total_difference/channel_count if channel_count else np.nan,
            'overlap_rgb_mae_channel_count': channel_count}


def boundary_jump(panorama, masks):
    """Colour jump across valid neighbouring pixels whose contributing images differ.

    Useful ONLY for same-H/same-mask blend comparisons; natural edges/exposure confound
    its absolute value. Invalid outer canvas is excluded, not treated as black content.
    """
    membership=np.zeros(masks[0].shape,np.uint32)
    for i,mask in enumerate(masks):
        membership |= mask.astype(np.uint32) << i
    total,count=0.,0
    values=panorama.astype(np.float32)
    for axis in (0,1):
        left=[slice(None),slice(None)];right=left.copy()
        left[axis]=slice(None,-1);right[axis]=slice(1,None)
        a,b=tuple(left),tuple(right)
        valid=(membership[a]!=0)&(membership[b]!=0)&(membership[a]!=membership[b])
        total+=np.abs(values[a][valid]-values[b][valid]).sum()
        count+=int(valid.sum())*3
    return {'blend_boundary_rgb_jump':float(total/count) if count else np.nan,
            'blend_boundary_channel_count':count}
