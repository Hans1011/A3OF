"""TT3 scoring core. Numerical functions copied unchanged from E:/TT3.py.
Reference SHA256: 1a6a6ecf757433f722dea4ad738487656e6b4dbf872a07c03c61f9dcd8bd885b
ROI is supplied by the acquisition service, not interactively selected.
"""

import cv2

import numpy as np

THRESHOLD = 55

MIN_AREA = 40

GAUSSIAN_KERNEL = (7, 7)

CLOSE_KERNEL_SIZE = (5, 5)

OPEN_KERNEL_SIZE = (3, 3)

ERODE_KERNEL_SIZE = (5, 5)

WHITE_THRESHOLD = 60

def preprocess_image(frame):
    """
    Grayscale conversion, Gaussian blur, thresholding, closing and opening.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, GAUSSIAN_KERNEL, 0)

    _, binary = cv2.threshold(
        blurred,
        THRESHOLD,
        255,
        cv2.THRESH_BINARY_INV
    )

    # Apply mild closing to fill small holes without joining nearby residues.
    kernel_close = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        CLOSE_KERNEL_SIZE
    )
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)

    # Mild opening removes narrow bridges.
    kernel_open = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        OPEN_KERNEL_SIZE
    )
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)

    return gray, blurred, binary

def apply_roi_mask(binary, gray_shape, roi):
    """
    Restrict the binary mask to the manually selected ROI.
    """
    x, y, w, h = roi

    mask = np.zeros(gray_shape, dtype=np.uint8)

    cv2.rectangle(
        mask,
        (x, y),
        (x + w, y + h),
        255,
        thickness=-1
    )

    binary_roi = cv2.bitwise_and(binary, mask)

    return binary_roi

def generate_filled_mask(mask_patch):
    """
    Fill holes within the mask.

    Input
        mask_patch: binary local mask for the current component

    Output
        filled_mask_patch: binary mask after filling holes
    """
    mask_patch_255 = (mask_patch * 255).astype(np.uint8)

    contours_fill, _ = cv2.findContours(
        mask_patch_255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    filled_mask_patch = np.zeros_like(mask_patch_255)

    cv2.drawContours(
        filled_mask_patch,
        contours_fill,
        -1,
        255,
        thickness=-1
    )

    filled_mask_patch = (filled_mask_patch > 0).astype(np.uint8)

    return filled_mask_patch

def correct_white_region_old_logic(roi_gray, mask_patch):
    """
    Legacy correction for bright regions.

    Procedure
    1. Fill holes inside the component to obtain filled_mask_patch.
    2. Identify bright patches inside the filled mask.
    3. Replace them with the mean intensity of dark pixels in the filled mask.
    4. Return the corrected roi_gray and filled_mask_patch.
    """
    corrected_roi = roi_gray.copy()

    # Fill internal holes.
    filled_mask_patch = generate_filled_mask(mask_patch)

    # Locate bright spots in the filled mask.
    white_mask = (
        (roi_gray > WHITE_THRESHOLD) &
        (filled_mask_patch > 0)
    ).astype(np.uint8)

    # Use the mean intensity of dark pixels to replace bright regions.
    non_white_pixels = roi_gray[
        (roi_gray <= WHITE_THRESHOLD) &
        (filled_mask_patch > 0)
    ]

    is_corrected = False

    if white_mask.sum() > 0 and non_white_pixels.size > 0:
        mean_val = int(np.mean(non_white_pixels))
        corrected_roi[white_mask > 0] = mean_val
        is_corrected = True

    return corrected_roi, white_mask, filled_mask_patch, is_corrected

def analyze_single_region(
    label,
    labels,
    stats,
    centroids,
    gray,
    corrected_gray,
    filled_white_mask_global
):
    """
    Measure the following quantities for one connected component.
    - area
    - gray_variance
    - mean_inverted_gray
    - solidity / convex hull area ratio
    - reward
    """
    area = stats[label, cv2.CC_STAT_AREA]

    if area <= MIN_AREA:
        return None

    x, y, w, h = stats[label, cv2.CC_STAT_LEFT:cv2.CC_STAT_HEIGHT + 1]

    # Global component mask
    mask_single = (labels == label).astype(np.uint8)

    # Local component mask and grayscale patch
    mask_patch = mask_single[y:y + h, x:x + w]
    roi_gray = gray[y:y + h, x:x + w].copy()

    # =========================
    # Legacy bright-region correction
    # =========================

    roi_gray_corrected, white_mask, filled_mask_patch, is_corrected = \
        correct_white_region_old_logic(
            roi_gray,
            mask_patch
        )

    if is_corrected:
        corrected_gray_patch = corrected_gray[y:y + h, x:x + w]
        corrected_gray_patch[white_mask > 0] = roi_gray_corrected[white_mask > 0]
        corrected_gray[y:y + h, x:x + w] = corrected_gray_patch

    # Track replaced regions for visualization.
    filled_white_mask_global[y:y + h, x:x + w][white_mask > 0] = 255

    # =========================
    # Blur the local patch again.
    # =========================

    roi_patch = cv2.GaussianBlur(
        roi_gray_corrected,
        GAUSSIAN_KERNEL,
        0
    )

    # =========================
    # Use the legacy convention below.
    # Compute subsequent statistics on filled_mask_patch.
    # The original mask_patch may contain holes.
    # =========================

    kernel_erode = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        ERODE_KERNEL_SIZE
    )

    eroded_mask_patch = cv2.erode(
        filled_mask_patch,
        kernel_erode,
        iterations=1
    )

    # Compute pixel count and mean intensity for the interior.
    true_pixels = roi_patch[eroded_mask_patch > 0]

    if true_pixels.size == 0:
        return None

    true_mean_gray = np.mean(true_pixels)

    # Replace edge values with the interior mean.
    roi_patch_modified = roi_patch.copy()

    edge_mask = (
        (filled_mask_patch == 1) &
        (eroded_mask_patch == 0)
    )

    roi_patch_modified[edge_mask] = true_mean_gray

    # Compute statistics over filled_mask_patch.
    masked_pixels = roi_patch_modified[filled_mask_patch > 0]

    region_gray_variance = np.var(masked_pixels)
    mean_gray = np.mean(masked_pixels)
    mean_inverted_gray = 255 - mean_gray

    # =========================
    # Contour and convex hull
    # =========================

    contours, _ = cv2.findContours(
        mask_single,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    max_contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(max_contour)

    original_area = cv2.contourArea(max_contour)
    convex_hull_area = cv2.contourArea(hull)

    if convex_hull_area > 0:
        area_ratio = original_area / convex_hull_area
    else:
        area_ratio = 0

    # =========================
    # Calculate reward
    # =========================

    if region_gray_variance > 0:
        raw_reward = (area * area_ratio ** 5) / region_gray_variance
        reward = np.sqrt(raw_reward)
    else:
        reward = 0

    cx, cy = centroids[label]

    return {
        "label": label,
        "area": area,
        "mean_inverted_gray": mean_inverted_gray,
        "reward": reward,
        "cx": cx,
        "cy": cy,
        "gray_variance": region_gray_variance,
        "contour": max_contour,
        "hull": hull,
        "solidity": area_ratio
    }

def analyze_regions(binary_roi, gray):
    """
    Analyze all connected components in the ROI.
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_roi,
        connectivity=8
    )

    region_info = []
    corrected_gray = gray.copy()

    # Track filled pixels for visualization.
    filled_white_mask_global = np.zeros_like(gray, dtype=np.uint8)

    for label in range(1, num_labels):
        info = analyze_single_region(
            label,
            labels,
            stats,
            centroids,
            gray,
            corrected_gray,
            filled_white_mask_global
        )

        if info is not None:
            region_info.append(info)

    return region_info, corrected_gray, stats, filled_white_mask_global

def score_frame(frame, roi):
    gray, blurred, binary = preprocess_image(frame)
    binary_roi = apply_roi_mask(binary, gray.shape, roi)
    regions, corrected, stats, white = analyze_regions(binary_roi, gray)
    regions.sort(key=lambda item: item["mean_inverted_gray"] * item["area"], reverse=True)
    base = regions[0] if regions else None
    reward = float(base["reward"]) if base else 0.0
    discounts = []
    if base is not None:
        for region in regions[1:]:
            factor = 1 - region["area"] / base["area"]
            reward *= factor
            discounts.append({"label": int(region["label"]), "factor": float(factor)})
    # Preserve TT3 exactly: no clipping of negative factors or zero variance policy.
    return {"reward": float(reward), "base_reward": float(base["reward"]) if base else 0.0,
            "baseline_label": int(base["label"]) if base else None,
            "regions": regions, "discounts": discounts, "roi": list(roi)}, binary_roi, corrected, white
