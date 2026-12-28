import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

# GAMUS class ids (EarthNets/RSI-MMSegmentation README): 0 others, 1 ground, 2 low vegetation,
# 3 buildings, 4 water, 5 road, 6 tree. Values below are id*30 (CLS image after *30 scaling).
CLASS_MAP = {
    0:   "background",   # others
    30:  "background",   # ground
    60:  "background",   # low vegetation
    90:  "building",     # GAMUS id 3
    120: "background",   # water (GAMUS id 4), disabled
    150: "road",         # GAMUS id 5
    180: "tree",         # GAMUS id 6
}

# True when the height map is already above-ground model height units (1 gray = 1 unit,
# e.g. the aerial height model or GAMUS AGL; metres not verified). Then no local-ground
# subtraction is applied.
HEIGHTS_ARE_AGL = False

HEIGHT_BIN_SIZE = 15  # Quantize 0-255 heights into bins of this size

# Minimum contour area in pixels per type. Drops mask speckles that used to
# become tiny phantom buildings (old threshold was 10 px for everything).
MIN_AREA = {
    "building": 60,
    "road":     200,
    "grass":    100,
    "tree":     25,
}

# Epsilon factor for polygon simplification per type
# Lower = more vertices = more accurate shape
_EPSILON_FACTOR = {
    "building": 0.015,   # tight approximation for buildings
    "road":     0.008,   # very tight for roads
    "grass":    0.012,   # tight for grass paths
    "tree":     0.04,    # trees stay rough — rendered as cones anyway
}

# Upper bound (px) on the simplification epsilon for buildings, roads and grass.
# A pure perimeter fraction cut big road networks and large roofs by tens of px.
# Capped at 4 px, drawn road IoU vs the segmenter mask 0.757 -> 0.958 and building
# 0.857 -> 0.943 on 40 GAMUS dev tiles, at about 1.5x to 1.7x the vertices.
_EPSILON_CAP_PX = 4.0

# If a building contour matches its minimum-area rectangle this well, snap the
# footprint to the rectangle. Removes mask wobble on boxy buildings.
_RECT_SNAP_IOU = 0.85

# Ring width (px) around a footprint used to estimate local ground level.
_RING_WIDTH = 5


def _clean_mask(mask, obj_type):
    """Morphological cleanup: open removes speckles, close fills pinholes."""
    if obj_type in ("building", "road", "grass"):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _snap_to_rect_if_boxy(cnt, mask_shape):
    """Return min-area-rect corners (as contour) when the contour is nearly rectangular."""
    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect).astype(np.int32)
    if cv2.contourArea(box) < 1:
        return None
    cnt_mask = np.zeros(mask_shape, dtype=np.uint8)
    box_mask = np.zeros(mask_shape, dtype=np.uint8)
    cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
    cv2.drawContours(box_mask, [box], -1, 255, -1)
    inter = np.logical_and(cnt_mask, box_mask).sum()
    union = np.logical_or(cnt_mask, box_mask).sum()
    if union > 0 and inter / union >= _RECT_SNAP_IOU:
        return box.reshape(-1, 1, 2)
    return None


def _contour_to_object(cnt, obj_type, cls, class_img_arr, height_img_arr):
    """Convert a single contour into an object dict with polygon points, height, and centroid."""
    area = cv2.contourArea(cnt)
    if area < MIN_AREA.get(obj_type, 10):
        return None

    eps_factor = _EPSILON_FACTOR.get(obj_type, 0.04)
    epsilon = eps_factor * cv2.arcLength(cnt, True)
    if obj_type in ("building", "road", "grass"):
        epsilon = min(epsilon, _EPSILON_CAP_PX)
    approx = cv2.approxPolyDP(cnt, epsilon, True)

    if len(approx) < 3:
        return None

    # Snap nearly-rectangular building footprints to their min-area rectangle.
    if obj_type == "building":
        snapped = _snap_to_rect_if_boxy(cnt, class_img_arr.shape[:2])
        if snapped is not None:
            approx = snapped

    h, w = class_img_arr.shape[:2]
    points = []
    for p in approx:
        x = p[0][0] / w - 0.5
        y = -(p[0][1] / h - 0.5)   # flip Y so +Y = up
        points.append([float(x), float(y)])

    # Height sampling: p90 inside the footprint relative to the local ground
    # ring around it. This stabilises against depth noise and removes the
    # phantom elevation the raw model leaves on flat ground.
    cnt_mask = np.zeros_like(height_img_arr, dtype=np.uint8)
    cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)

    heights_inside = height_img_arr[cnt_mask == 255]
    if len(heights_inside) == 0:
        return None

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_RING_WIDTH * 2 + 1,) * 2)
    ring = cv2.dilate(cnt_mask, kernel) - cnt_mask
    ring_same_class = (class_img_arr == cls)
    ground_ring = (ring == 255) & (~ring_same_class)
    if ground_ring.sum() >= 10:
        ground_level = float(np.median(height_img_arr[ground_ring]))
    else:
        # Fallback: median over all pixels of other classes (approx. ground)
        other = ~ring_same_class
        ground_level = float(np.median(height_img_arr[other])) if other.any() else 0.0

    if HEIGHTS_ARE_AGL:
        ground_level = 0.0
    rel_height = float(np.percentile(heights_inside, 90)) - ground_level
    median_height = max(0.0, rel_height)

    # Centroid (normalised the same way as points)
    M = cv2.moments(cnt)
    if M['m00'] != 0:
        cx_px = M['m10'] / M['m00']
        cy_px = M['m01'] / M['m00']
    else:
        cx_px, cy_px = float(approx[0][0][0]), float(approx[0][0][1])

    cx_norm = cx_px / w - 0.5
    cy_norm = -(cy_px / h - 0.5)

    return {
        "type": obj_type,
        "points": points,
        "cx": float(cx_norm),
        "cy": float(cy_norm),
        "height": median_height,
        "contour": cnt,           # kept temporarily for overlap filtering
        "centroid": (int(cx_px), int(cy_px)),
    }


_ROAD_HOLE_MIN_AREA = 40


def _road_objects_with_holes(mask, cls, class_img_arr, height_img_arr):
    """Road network polygons that keep the city blocks between roads as holes.

    RETR_EXTERNAL alone filled every block enclosed by roads, which painted
    whole neighbourhoods as road.
    """
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    if hierarchy is None:
        return out
    h, w = class_img_arr.shape[:2]
    for i, cnt in enumerate(contours):
        if hierarchy[0][i][3] != -1:
            continue  # a hole, handled with its parent
        obj = _contour_to_object(cnt, "road", cls, class_img_arr, height_img_arr)
        if not obj:
            continue
        obj["height"] = 0.0
        holes = []
        child = hierarchy[0][i][2]
        while child != -1:
            hc = contours[child]
            if cv2.contourArea(hc) >= _ROAD_HOLE_MIN_AREA:
                ap = cv2.approxPolyDP(hc, min(0.01 * cv2.arcLength(hc, True), _EPSILON_CAP_PX), True)
                if len(ap) >= 3:
                    holes.append([[float(p[0][0] / w - 0.5), float(-(p[0][1] / h - 0.5))] for p in ap])
            child = hierarchy[0][child][0]
        obj["holes"] = holes
        out.append(obj)
    return out


def _split_building_by_height(cnt, cls, class_img_arr, height_img_arr):
    """
    Split a single building contour into sub-buildings based on height variation.
    Uses height-bin quantization + connected components to separate regions
    of different heights within the same contour.
    """
    # Create mask for this contour
    cnt_mask = np.zeros_like(height_img_arr, dtype=np.uint8)
    cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)

    # Get height values inside contour
    heights_inside = height_img_arr[cnt_mask == 255]
    if len(heights_inside) == 0:
        return []

    # Check if splitting is needed: if height range is small, keep as one object
    h_min, h_max = heights_inside.min(), heights_inside.max()
    if (h_max - h_min) < HEIGHT_BIN_SIZE:
        obj = _contour_to_object(cnt, "building", cls, class_img_arr, height_img_arr)
        return [obj] if obj else []

    # Quantize heights into bins
    masked_heights = np.where(cnt_mask == 255, height_img_arr, 0).astype(np.float32)
    quantized = (masked_heights / HEIGHT_BIN_SIZE).astype(np.int32)

    sub_objects = []
    unique_bins = np.unique(quantized[cnt_mask == 255])

    for bin_val in unique_bins:
        # Create mask for this height bin within the contour
        bin_mask = ((quantized == bin_val) & (cnt_mask == 255)).astype(np.uint8) * 255

        # Apply morphological opening to clean up noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel)

        # Find connected components in this height bin
        num_labels, labels = cv2.connectedComponents(bin_mask)

        for label_id in range(1, num_labels):  # skip background (0)
            component_mask = (labels == label_id).astype(np.uint8) * 255

            # Find contours of this component
            sub_contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for sub_cnt in sub_contours:
                obj = _contour_to_object(sub_cnt, "building", cls, class_img_arr, height_img_arr)
                if obj:
                    sub_objects.append(obj)

    return sub_objects if sub_objects else []


def extract_features(class_img_arr, height_img_arr):
    if class_img_arr.shape != height_img_arr.shape:
        class_img_arr = cv2.resize(class_img_arr, (height_img_arr.shape[1], height_img_arr.shape[0]), interpolation=cv2.INTER_NEAREST)

    unique_classes = np.unique(class_img_arr)
    raw_objects = []

    global_median_depth = np.median(height_img_arr)

    for cls in unique_classes:
        obj_type = CLASS_MAP.get(int(cls), "background")

        if obj_type == "background":
            continue

        mask = (class_img_arr == cls).astype(np.uint8) * 255
        mask = _clean_mask(mask, obj_type)

        if obj_type == "road":
            raw_objects.extend(_road_objects_with_holes(mask, cls, class_img_arr, height_img_arr))
            continue

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_AREA.get(obj_type, 10):
                continue

            if obj_type == "building":
                # Split buildings by height variation
                sub_buildings = _split_building_by_height(cnt, cls, class_img_arr, height_img_arr)
                for b in sub_buildings:
                    # If building barely rises above local ground, it's likely
                    # a misclassified road or grass patch
                    # A segmenter building whose model height is near zero was
                    # previously relabelled grass and vanished from the 3D view
                    # (about 14% of building pixels on GAMUS dev tiles, Philadelphia
                    # worst). Keep it as a building and flag it; the height is
                    # kept as estimated and the viewer applies its display floor.
                    if b["height"] <= 5:
                        b["low_height"] = True
                raw_objects.extend(sub_buildings)
            elif obj_type in ("road", "grass"):
                # Road and Grass polygons — no height needed
                obj = _contour_to_object(cnt, obj_type, cls, class_img_arr, height_img_arr)
                if obj:
                    obj["height"] = 0.0   # ground level
                    raw_objects.append(obj)
            else:
                # Non-building objects (trees etc.)
                obj = _contour_to_object(cnt, obj_type, cls, class_img_arr, height_img_arr)
                if obj:
                    if obj["height"] <= 5:
                        obj["type"] = "grass"
                        obj["height"] = 0.0
                    raw_objects.append(obj)

    # Filter overlapping objects (remove trees inside buildings)
    buildings = [obj for obj in raw_objects if obj['type'] == 'building']
    trees = [obj for obj in raw_objects if obj['type'] == 'tree']
    roads = [obj for obj in raw_objects if obj['type'] == 'road']
    grass = [obj for obj in raw_objects if obj['type'] == 'grass']
    other = [obj for obj in raw_objects if obj['type'] not in ('building', 'tree', 'road', 'grass')]

    filtered_trees = []
    for tree in trees:
        is_inside_building = False
        for bldg in buildings:
            if cv2.pointPolygonTest(bldg['contour'], tree['centroid'], False) >= 0:
                is_inside_building = True
                break
        if not is_inside_building:
            filtered_trees.append(tree)

    objects = buildings + filtered_trees + roads + grass + other
    for obj in objects:
        obj.pop('contour', None)
        obj.pop('centroid', None)

    return objects
