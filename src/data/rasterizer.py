import numpy as np
from PIL import Image, ImageDraw
from typing import List, Optional, Tuple


def _principal_axis(points: np.ndarray) -> np.ndarray:
    """Return a unit direction vector along the principal spread of 2D points."""
    centered = points - points.mean(axis=0, keepdims=True)
    if len(centered) < 2:
        return np.array([0.0, 1.0], dtype=np.float64)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        return np.array([0.0, 1.0], dtype=np.float64)
    return axis / norm


def _detect_longitudinal_axis_row(
    x1_coords: List[float],
    y1_coords: List[float],
    x2_coords: List[float],
    y2_coords: List[float],
) -> bool:
    """
    Detect whether row 0 is EchoNet-Dynamic's longitudinal major axis
    (apex-to-mitral-base line) rather than a transverse Simpson's disk chord.
    """
    if len(x1_coords) < 4:
        return False

    v0 = np.array(
        [float(x2_coords[0]) - float(x1_coords[0]), float(y2_coords[0]) - float(y1_coords[0])],
        dtype=np.float64,
    )
    l0 = float(np.linalg.norm(v0))
    if l0 < 1e-6:
        return False
    u0 = v0 / l0

    p1_rest = np.column_stack([x1_coords[1:], y1_coords[1:]]).astype(np.float64)
    p2_rest = np.column_stack([x2_coords[1:], y2_coords[1:]]).astype(np.float64)
    midpoints = 0.5 * (p1_rest + p2_rest)
    stack_axis = _principal_axis(midpoints)

    chords = p2_rest - p1_rest
    chord_norms = np.linalg.norm(chords, axis=1)
    valid = chord_norms > 1e-6
    if not np.any(valid):
        return False

    chord_units = chords[valid] / chord_norms[valid, None]
    ref_idx = int(np.argmax(chord_norms[valid]))
    ref_dir = chord_units[ref_idx]
    signs = np.where((chord_units @ ref_dir) < 0.0, -1.0, 1.0)[:, None]
    mean_chord_dir = (chord_units * signs).mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_chord_dir))
    if mean_norm < 1e-6:
        return False
    mean_chord_dir /= mean_norm

    align_with_stack = abs(float(np.dot(u0, stack_axis)))
    align_with_chords = abs(float(np.dot(u0, mean_chord_dir)))

    return align_with_stack > 0.6 and align_with_stack > (align_with_chords + 0.15)


def coordinates_to_polygon(
    x1_coords: List[float],
    y1_coords: List[float],
    x2_coords: List[float],
    y2_coords: List[float],
    exclude_axis_row: Optional[bool] = None,
) -> List[Tuple[float, float]]:
    """
    Assemble paired Simpson's disk coordinates into a clean, non-self-intersecting
    closed polygon boundary.

    In EchoNet-Dynamic VolumeTracings.csv, row 0 is the longitudinal major axis
    (apex to mitral valve base midpoint), while rows 1..20 are transverse Simpson's
    disk chords. Excluding the interior major axis segment prevents drawing a
    vertical slit down the middle of the LV cavity.

    Args:
        x1_coords, y1_coords: First endpoint coordinates for each row.
        x2_coords, y2_coords: Second endpoint coordinates for each row.
        exclude_axis_row: If True, always treat row 0 as the longitudinal axis.
                          If False, treat all rows as transverse chords.
                          If None (default), auto-detect via chord geometry.
    """
    n_rows = len(x1_coords)
    if n_rows == 0:
        return []

    has_axis = (
        _detect_longitudinal_axis_row(x1_coords, y1_coords, x2_coords, y2_coords)
        if exclude_axis_row is None
        else bool(exclude_axis_row and n_rows >= 2)
    )

    axis_endpoints: List[np.ndarray] = []
    start_idx = 0
    if has_axis:
        axis_endpoints = [
            np.array([float(x1_coords[0]), float(y1_coords[0])], dtype=np.float64),
            np.array([float(x2_coords[0]), float(y2_coords[0])], dtype=np.float64),
        ]
        start_idx = 1

    p1 = np.column_stack([x1_coords[start_idx:], y1_coords[start_idx:]]).astype(np.float64)
    p2 = np.column_stack([x2_coords[start_idx:], y2_coords[start_idx:]]).astype(np.float64)
    if len(p1) == 0:
        return []

    midpoints = 0.5 * (p1 + p2)
    origin = midpoints.mean(axis=0)
    u = _principal_axis(midpoints)
    normal = np.array([-u[1], u[0]], dtype=np.float64)

    # Order transverse chords monotonically along the longitudinal axis
    projections = (midpoints - origin) @ u
    order = np.argsort(projections, kind="mergesort")
    p1 = p1[order]
    p2 = p2[order]
    projections = projections[order]

    # Ensure endpoints stay consistently on opposite sides (+normal vs -normal)
    # so consecutive chords never cross into a bowtie self-intersection.
    side1: List[Tuple[float, float]] = []
    side2: List[Tuple[float, float]] = []
    prev_l: Optional[np.ndarray] = None
    prev_r: Optional[np.ndarray] = None

    for a, b in zip(p1, p2):
        lateral = float(np.dot(a - b, normal))
        if abs(lateral) > 1e-6:
            left_pt, right_pt = (a, b) if lateral >= 0.0 else (b, a)
        elif prev_l is not None and prev_r is not None:
            keep_cost = float(np.linalg.norm(a - prev_l) + np.linalg.norm(b - prev_r))
            swap_cost = float(np.linalg.norm(b - prev_l) + np.linalg.norm(a - prev_r))
            left_pt, right_pt = (a, b) if keep_cost <= swap_cost else (b, a)
        else:
            left_pt, right_pt = a, b

        side1.append((float(left_pt[0]), float(left_pt[1])))
        side2.append((float(right_pt[0]), float(right_pt[1])))
        prev_l, prev_r = left_pt, right_pt

    # Optionally include outer apex/base cap endpoints from row 0 ONLY when they
    # lie strictly outside the chord stack span (never inside the LV cavity).
    low_cap: List[Tuple[float, float]] = []
    high_cap: List[Tuple[float, float]] = []
    if axis_endpoints:
        s_min = float(projections[0])
        s_max = float(projections[-1])
        low_candidates = []
        high_candidates = []
        for pt in axis_endpoints:
            s_pt = float(np.dot(pt - origin, u))
            if s_pt < s_min - 1e-3:
                low_candidates.append((s_pt, pt))
            elif s_pt > s_max + 1e-3:
                high_candidates.append((s_pt, pt))
        if low_candidates:
            low_candidates.sort(key=lambda item: item[0])
            pt = low_candidates[0][1]
            low_cap.append((float(pt[0]), float(pt[1])))
        if high_candidates:
            high_candidates.sort(key=lambda item: item[0], reverse=True)
            pt = high_candidates[0][1]
            high_cap.append((float(pt[0]), float(pt[1])))

    # Trace closed outer contour: low_cap -> side1 (low->high) -> high_cap -> side2 (high->low)
    return low_cap + side1 + high_cap + side2[::-1]


def rasterize_lv_mask(
    x1_coords: List[float],
    y1_coords: List[float],
    x2_coords: List[float],
    y2_coords: List[float],
    orig_shape: Tuple[int, int] = (112, 112),
    target_shape: Tuple[int, int] = (112, 112),
    exclude_axis_row: Optional[bool] = None,
) -> np.ndarray:
    """
    Rasterize Simpson's disk coordinate tracings into a filled binary mask.

    Args:
        x1_coords, y1_coords: First endpoint coordinates (including optional row 0 axis).
        x2_coords, y2_coords: Second endpoint coordinates (including optional row 0 axis).
        orig_shape: (orig_height, orig_width) of coordinates in CSV.
        target_shape: (target_height, target_width) of output mask (e.g., 112x112).
        exclude_axis_row: Optional override for excluding row 0 longitudinal axis
                          (None = auto-detect EchoNet-Dynamic row 0 axis).

    Returns:
        np.ndarray of shape target_shape, uint8 binary mask (1 inside LV, 0 outside).
    """
    if not x1_coords or len(x1_coords) < 3:
        return np.zeros(target_shape, dtype=np.uint8)

    orig_h, orig_w = orig_shape
    target_h, target_w = target_shape

    scale_x = target_w / float(orig_w)
    scale_y = target_h / float(orig_h)

    scaled_x1 = [x * scale_x for x in x1_coords]
    scaled_y1 = [y * scale_y for y in y1_coords]
    scaled_x2 = [x * scale_x for x in x2_coords]
    scaled_y2 = [y * scale_y for y in y2_coords]

    poly = coordinates_to_polygon(
        scaled_x1,
        scaled_y1,
        scaled_x2,
        scaled_y2,
        exclude_axis_row=exclude_axis_row,
    )
    if len(poly) < 3:
        return np.zeros(target_shape, dtype=np.uint8)

    mask_img = Image.new("L", (target_w, target_h), 0)
    ImageDraw.Draw(mask_img).polygon(poly, outline=1, fill=1)

    return np.array(mask_img, dtype=np.uint8)
