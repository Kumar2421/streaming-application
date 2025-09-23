import json
from pathlib import Path
from config import FRAME_W, FRAME_H

stream_rois = {}
ROIS_JSON_PATH = Path("/mnt/additional-disk/boxmot/rois.json")

def point_in_polygon(point, polygon):
    x, y = point
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    px1, py1 = polygon[0]
    for i in range(n + 1):
        px2, py2 = polygon[i % n]
        if y > min(py1, py2):
            if y <= max(py1, py2):
                if x <= max(px1, px2):
                    if py1 != py2:
                        xinters = (y - py1) * (px2 - px1) / (py2 - py1 + 1e-9) + px1
                    else:
                        xinters = px1
                    if px1 == px2 or x <= xinters:
                        inside = not inside
        px1, py1 = px2, py2
    return inside

def is_any_roi(stream_id, point):
    rois_for_stream = stream_rois.get(str(stream_id), {})
    for roi_name, polygon in rois_for_stream.items():
        if point_in_polygon(point, polygon):
            return roi_name
    return None

def scale_roi_polygon(polygon_coords, width, height):
    if polygon_coords and all(0 <= val <= 1 for val in polygon_coords[0]):
        return [[int(x * width), int(y * height)] for x, y in polygon_coords]
    return polygon_coords

def read_rois_json(filepath):
    global stream_rois
    print(f"[INFO] Attempting to read ROI file from {filepath}")
    try:
        with open(filepath, 'r') as f:
            rois_raw = json.load(f)
        
        scaled_rois_temp = {}
        for stream_id, zones_data in rois_raw.items():
            scaled_rois_for_stream = {}
            for zone_name, polygon_coords in zones_data.items():
                scaled = scale_roi_polygon(polygon_coords, FRAME_W, FRAME_H)
                scaled_rois_for_stream[zone_name] = scaled
            scaled_rois_temp[stream_id] = scaled_rois_for_stream
        
        stream_rois = scaled_rois_temp
        print(f"[INFO] Successfully loaded and scaled ROIs from {filepath}")
    except FileNotFoundError:
        print(f"[WARNING] ROI file not found at {filepath}. No ROIs loaded.")
        stream_rois = {}
    except json.JSONDecodeError as e:
        print(f"[ERROR] read_rois_json: Failed to parse JSON from {filepath}: {e}")
        stream_rois = {}
    except Exception as e:
        print(f"[ERROR] read_rois_json: An unexpected error occurred while loading ROIs from {filepath}: {e}")

# Initial load
read_rois_json(ROIS_JSON_PATH)
