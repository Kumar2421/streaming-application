import json

filepath="/home/quadro/boxmot/rois.json"
# --- ROI Polygon Utilities ---
stream_rois = {}

def point_in_polygon(point, polygon):
    """Ray casting algorithm for point-in-polygon test."""
    # print(f"[DEBUG] point_in_polygon: Checking if point {point} is in polygon {polygon}")
    x, y = point
    inside = False
    n = len(polygon)
    px1, py1 = polygon[0]
    for i in range(n+1):
        px2, py2 = polygon[i % n]
        if y > min(py1, py2):
            if y <= max(py1, py2):
                if x <= max(px1, px2):
                    if py1 != py2:
                        xinters = (y - py1) * (px2 - px1) / (py2 - py1 + 1e-9) + px1
                    if px1 == px2 or x <= xinters:
                        inside = not inside
        px1, py1 = px2, py2
    # print(f"[DEBUG] point_in_polygon: Result for point {point} in polygon {polygon} is {inside}")
    return inside

def is_any_roi(stream_id, point):
    """Check if point is inside any ROI polygon for this stream."""
    rois = stream_rois.get(stream_id, [])
    # print(f"[DEBUG] is_any_roi: stream_id={stream_id}, point={point}, rois={rois}")
    for poly in rois:
        if point_in_polygon(point, poly):
            # print(f"[DEBUG] is_any_roi: point {point} is inside ROI polygon {poly} for stream {stream_id}")
            return True
    # print(f"[DEBUG] is_any_roi: point {point} is NOT inside any ROI for stream {stream_id}")
    return False



from src.config import FRAME_W, FRAME_H

def scale_roi_polygon(polygon, width, height):
    # If all coordinates are between 0 and 1, treat as normalized
    if all(0 <= x <= 1 and 0 <= y <= 1 for x, y in polygon):
        return [[int(x * width), int(y * height)] for x, y in polygon]
    return polygon

def read_rois_json(filepath):
    global stream_rois
    # print(f"[DEBUG] read_rois_json: Attempting to read ROI file from {filepath}")
    try:
        with open(filepath, 'r') as f:
            rois_raw = json.load(f)
        # Scale polygons if needed
        scaled_rois = {}
        for stream_id, polygons in rois_raw.items():
            scaled_polys = []
            for poly in polygons:
                scaled = scale_roi_polygon(poly, FRAME_W, FRAME_H)
                # Warn if any point is outside frame
                for x, y in scaled:
                    if not (0 <= x < FRAME_W and 0 <= y < FRAME_H):
                        print(f"[WARNING] ROI point ({x},{y}) for stream {stream_id} is outside frame size {FRAME_W}x{FRAME_H}")
                scaled_polys.append(scaled)
            scaled_rois[stream_id] = scaled_polys
        stream_rois = scaled_rois
        # print(f"[DEBUG] read_rois_json: Loaded and scaled ROIs from {filepath}: {stream_rois}")
    except Exception as e:
        print(f"[ERROR] read_rois_json: Failed to load ROIs from {filepath}: {e}")
