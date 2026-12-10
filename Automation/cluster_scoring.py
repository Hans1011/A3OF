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
    灰度化、Gaussian blur、二值化、形态学闭运算和开运算
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, GAUSSIAN_KERNEL, 0)

    _, binary = cv2.threshold(
        blurred,
        THRESHOLD,
        255,
        cv2.THRESH_BINARY_INV
    )

    # 轻微闭运算：填小洞，不强行连接相邻残留
    kernel_close = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        CLOSE_KERNEL_SIZE
    )
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)

    # 轻微开运算：去掉细小连接桥
    kernel_open = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        OPEN_KERNEL_SIZE
    )
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)

    return gray, blurred, binary

def apply_roi_mask(binary, gray_shape, roi):
    """
    根据手动选择的 ROI 生成 mask，只保留 ROI 内二值区域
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
    生成填满内部孔洞的 mask。

    输入：
        mask_patch: 当前 connected component 的局部 mask，取值为 0 或 1

    输出：
        filled_mask_patch: 填满内部孔洞后的 mask，取值为 0 或 1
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
    旧版白色修补逻辑。

    逻辑：
    1. 先把 connected component 内部孔洞填满，得到 filled_mask_patch；
    2. 在 filled_mask_patch 内检测白色亮斑/白洞；
    3. 用 filled_mask_patch 内部暗像素的平均灰度填补白色区域；
    4. 返回修补后的 roi_gray，以及 filled_mask_patch。
    """
    corrected_roi = roi_gray.copy()

    # 生成填满内部孔洞后的 mask
    filled_mask_patch = generate_filled_mask(mask_patch)

    # 在 filled_mask_patch 内寻找白色亮斑/白洞
    white_mask = (
        (roi_gray > WHITE_THRESHOLD) &
        (filled_mask_patch > 0)
    ).astype(np.uint8)

    # 用 filled_mask_patch 内部的暗像素均值填补白色区域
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
    对单个 connected component 计算：
    - 面积 area
    - 灰度方差 gray_variance
    - 平均反灰度 mean_inverted_gray
    - solidity / convex hull area ratio
    - reward
    """
    area = stats[label, cv2.CC_STAT_AREA]

    if area <= MIN_AREA:
        return None

    x, y, w, h = stats[label, cv2.CC_STAT_LEFT:cv2.CC_STAT_HEIGHT + 1]

    # 当前 component 的全局 mask
    mask_single = (labels == label).astype(np.uint8)

    # 当前 component 的局部 mask 和局部灰度图
    mask_patch = mask_single[y:y + h, x:x + w]
    roi_gray = gray[y:y + h, x:x + w].copy()

    # =========================
    # 旧版白色修补逻辑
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

    # 记录被填补的白色区域，用于可视化
    filled_white_mask_global[y:y + h, x:x + w][white_mask > 0] = 255

    # =========================
    # 重新模糊，仅对当前局部区域
    # =========================

    roi_patch = cv2.GaussianBlur(
        roi_gray_corrected,
        GAUSSIAN_KERNEL,
        0
    )

    # =========================
    # 注意：
    # 这里改回旧逻辑，后续统计都使用 filled_mask_patch
    # 而不是原始 mask_patch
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

    # 计算真实区域像素和平均灰度
    true_pixels = roi_patch[eroded_mask_patch > 0]

    if true_pixels.size == 0:
        return None

    true_mean_gray = np.mean(true_pixels)

    # 用真实区域平均灰度替换边缘区域
    roi_patch_modified = roi_patch.copy()

    edge_mask = (
        (filled_mask_patch == 1) &
        (eroded_mask_patch == 0)
    )

    roi_patch_modified[edge_mask] = true_mean_gray

    # 使用 filled_mask_patch 区域内像素计算统计量
    masked_pixels = roi_patch_modified[filled_mask_patch > 0]

    region_gray_variance = np.var(masked_pixels)
    mean_gray = np.mean(masked_pixels)
    mean_inverted_gray = 255 - mean_gray

    # =========================
    # 轮廓和凸包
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
    # Reward 计算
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
    对 ROI 内所有 connected components 进行分析
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_roi,
        connectivity=8
    )

    region_info = []
    corrected_gray = gray.copy()

    # 记录哪些像素被白区填补过，用于可视化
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
