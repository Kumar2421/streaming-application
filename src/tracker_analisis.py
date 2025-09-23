
import cv2
import numpy as np
import json
from pathlib import Path
import time
import base64

# Assuming these can be imported from the existing tracker or config
from roi_utils import stream_rois, read_rois_json, ROIS_JSON_PATH
from config import FRAME_W, FRAME_H
HOMOGRAPHY_MAPS_PATH = Path("/mnt/additional-disk/boxmot/homography_maps.json")
homography_matrices = {}

def load_homography_maps():
    """Loads homography matrices from the JSON file."""
    global homography_matrices
    if HOMOGRAPHY_MAPS_PATH.exists():
        try:
            with open(HOMOGRAPHY_MAPS_PATH, 'r') as f:
                homography_matrices = json.load(f)
            print("[INFO] Homography maps loaded successfully.")
        except json.JSONDecodeError:
            print("[ERROR] Failed to decode homography_maps.json.")
            homography_matrices = {}
    else:
        print("[INFO] homography_maps.json not found. Creating it.")
        with open(HOMOGRAPHY_MAPS_PATH, 'w') as f:
            json.dump({}, f)
        homography_matrices = {}

def get_homography_matrix(stream_id):
    """Gets the homography matrix for a given stream_id."""
    matrix_data = homography_matrices.get(str(stream_id))
    if matrix_data and 'matrix' in matrix_data:
        return np.array(matrix_data['matrix'])
    
    return None

def save_homography_matrix(stream_id, matrix, source_points=None, dest_points=None):
    """Saves a homography matrix for a given stream_id."""
    global homography_matrices
    homography_matrices[str(stream_id)] = {
        'matrix': matrix.tolist() if isinstance(matrix, np.ndarray) else matrix,
        'source_points': source_points,
        'dest_points': dest_points,
        'timestamp': time.time()
    }
    try:
        with open(HOMOGRAPHY_MAPS_PATH, 'w') as f:
            json.dump(homography_matrices, f, indent=2)
        print(f"[INFO] Homography matrix saved for stream_id: {stream_id}")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to save homography matrix: {e}")
        return False

def get_all_homography_matrices():
    """Returns all homography matrices."""
    return homography_matrices

def delete_homography_matrix(stream_id):
    """Deletes the homography matrix for a given stream_id."""
    global homography_matrices
    if str(stream_id) in homography_matrices:
        del homography_matrices[str(stream_id)]
        try:
            with open(HOMOGRAPHY_MAPS_PATH, 'w') as f:
                json.dump(homography_matrices, f, indent=2)
            print(f"[INFO] Homography matrix deleted for stream_id: {stream_id}")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to delete homography matrix: {e}")
            return False
    return False

def calculate_homography_from_points(source_points, dest_points):
    """Calculate homography matrix from source and destination points."""
    if len(source_points) != 4 or len(dest_points) != 4:
        raise ValueError("Exactly 4 points are required for homography calculation")
    
    src_pts = np.float32(source_points)
    dst_pts = np.float32(dest_points)
    
    matrix, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if matrix is None:
        raise ValueError("Could not calculate homography matrix from given points")
    
    return matrix

def transform_points_to_bev(points, matrix, map_size=(500, 500)):
    """Transforms points to Bird's Eye View using the homography matrix with validation."""
    if matrix is None or len(points) == 0:
        return []
    
    try:
        points_np = np.float32(points).reshape(-1, 1, 2)
        transformed_points_np = cv2.perspectiveTransform(points_np, matrix)
        
        if transformed_points_np is None:
            return []
        
        # Reshape and filter points that are within the map bounds
        transformed_points = transformed_points_np.reshape(-1, 2)
        valid_points = []
        
        for point in transformed_points:
            x, y = point[0], point[1]
            # Only include points within the map boundaries
            if 0 <= x < map_size[0] and 0 <= y < map_size[1]:
                valid_points.append([x, y])
        
        return valid_points
        
    except Exception as e:
        print(f"[ERROR] Failed to transform points to BEV: {e}")
        return []

def generate_heatmap(bev_points, map_size=(500, 500), person_radius=25, blur_kernel=61, intensity_scale=1.5):
    """Generates an improved crowd density heatmap from BEV points."""
    heatmap = np.zeros((map_size[1], map_size[0]), dtype=np.float32)
    
    if len(bev_points) > 0:
        # Create density map with overlapping circles for realistic crowd representation
        for x, y in bev_points:
            if 0 <= x < map_size[0] and 0 <= y < map_size[1]:
                # Create a more realistic person footprint with gradient
                center = (int(x), int(y))
                
                # Draw main circle with full intensity
                cv2.circle(heatmap, center, radius=person_radius, color=1.0, thickness=-1)
                
                # Add outer ring with reduced intensity for smoother blending
                cv2.circle(heatmap, center, radius=person_radius + 10, color=0.3, thickness=-1)
        
        # Apply multiple Gaussian blurs for smoother, more realistic heatmap
        # First blur for local smoothing
        heatmap = cv2.GaussianBlur(heatmap, (blur_kernel, blur_kernel), 0)
        
        # Second blur for global smoothing
        heatmap = cv2.GaussianBlur(heatmap, (31, 31), 0)
        
        # Apply intensity scaling for better contrast
        heatmap = heatmap * intensity_scale
        
        # Normalize to 0-255 range
        heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
        
        # Apply enhanced colormap with better color distribution
        heatmap_colored = cv2.applyColorMap(np.uint8(heatmap), cv2.COLORMAP_JET)
        
        # Add subtle grid overlay for better spatial reference
        grid_spacing = 50
        for i in range(0, map_size[0], grid_spacing):
            cv2.line(heatmap_colored, (i, 0), (i, map_size[1]), (50, 50, 50), 1)
        for i in range(0, map_size[1], grid_spacing):
            cv2.line(heatmap_colored, (0, i), (map_size[0], i), (50, 50, 50), 1)
            
    else:
        # Create empty heatmap with dark blue background and grid
        heatmap_colored = np.full((map_size[1], map_size[0], 3), [20, 20, 40], dtype=np.uint8)
        
        # Add grid for empty heatmap too
        grid_spacing = 50
        for i in range(0, map_size[0], grid_spacing):
            cv2.line(heatmap_colored, (i, 0), (i, map_size[1]), (40, 40, 60), 1)
        for i in range(0, map_size[1], grid_spacing):
            cv2.line(heatmap_colored, (0, i), (map_size[0], i), (40, 40, 60), 1)
    
    return heatmap_colored

def create_bev_visualization(bev_points, bev_rois, map_size=(500, 500), show_grid=True):
    """Creates a comprehensive bird's eye view visualization with points and ROI overlays."""
    # Create base image with dark background
    bev_image = np.full((map_size[1], map_size[0], 3), [30, 30, 50], dtype=np.uint8)
    
    if show_grid:
        # Add coordinate grid
        grid_spacing = 50
        for i in range(0, map_size[0], grid_spacing):
            color = (60, 60, 80) if i % (grid_spacing * 2) == 0 else (40, 40, 60)
            cv2.line(bev_image, (i, 0), (i, map_size[1]), color, 1)
        for i in range(0, map_size[1], grid_spacing):
            color = (60, 60, 80) if i % (grid_spacing * 2) == 0 else (40, 40, 60)
            cv2.line(bev_image, (0, i), (map_size[0], i), color, 1)
    
    # Draw ROI polygons
    if bev_rois:
        for i, roi_poly in enumerate(bev_rois):
            if len(roi_poly) >= 3:
                roi_points = np.array(roi_poly, dtype=np.int32)
                # Draw ROI with different colors
                color = (0, 255, 255) if i == 0 else (255, 0, 255) if i == 1 else (0, 255, 0)
                cv2.polylines(bev_image, [roi_points], True, color, 2)
                cv2.fillPoly(bev_image, [roi_points], (*color, 30))  # Semi-transparent fill
    
    # Draw person points
    for point in bev_points:
        x, y = int(point[0]), int(point[1])
        if 0 <= x < map_size[0] and 0 <= y < map_size[1]:
            # Draw person as a circle with a small cross
            cv2.circle(bev_image, (x, y), 8, (0, 255, 0), -1)  # Green circle
            cv2.circle(bev_image, (x, y), 8, (255, 255, 255), 2)  # White border
            # Add small cross for better visibility
            cv2.line(bev_image, (x-3, y), (x+3, y), (255, 255, 255), 1)
            cv2.line(bev_image, (x, y-3), (x, y+3), (255, 255, 255), 1)
    
    return bev_image

def detect_crowd(bev_points, bev_roi_polygon, threshold=5, density_threshold=0.02):
    """Enhanced crowd detection with density analysis within a BEV ROI."""
    if not bev_roi_polygon or len(bev_roi_polygon) < 3:
        return False, 0, 0.0
    
    # Convert ROI polygon to numpy array for point-in-polygon testing
    bev_roi_polygon_np = np.array(bev_roi_polygon, dtype=np.int32)
    
    # Count people within the ROI
    count = 0
    for x, y in bev_points:
        if cv2.pointPolygonTest(bev_roi_polygon_np, (float(x), float(y)), False) >= 0:
            count += 1
    
    # Calculate ROI area for density analysis
    roi_area = cv2.contourArea(bev_roi_polygon_np)
    density = float(count / roi_area) if roi_area > 0 else 0.0
    
    # Crowd detection based on both count and density
    is_crowded = count >= threshold or density >= density_threshold
    
    return is_crowded, count, density

def validate_analytics_data(data, stream_id):
    """Validates and ensures analytics data has all required fields."""
    import numpy as np
    
    required_fields = [
        "bev_data", "heatmap_image", "bev_visualization", "crowd_alert",
        "crowd_density", "crowd_count_in_roi", "person_count", "vehicle_count",
        "safety_alerts", "fire_alerts", "roi_zones", "roi_data"
    ]
    
    for field in required_fields:
        if field not in data:
            print(f"[Analytics Pipeline] Missing field '{field}' in data for {stream_id}")
            return False
    
    # Validate image data
    if not data["heatmap_image"] or len(data["heatmap_image"]) < 100:
        print(f"[Analytics Pipeline] Invalid heatmap image data for {stream_id}")
        return False
        
    if not data["bev_visualization"] or len(data["bev_visualization"]) < 100:
        print(f"[Analytics Pipeline] Invalid BEV visualization data for {stream_id}")
        return False
    
    # Ensure numeric fields are Python native types, not numpy types
    numeric_fields = ["crowd_density", "crowd_count_in_roi", "vehicle_count", "safety_alerts", "fire_alerts", "roi_zones"]
    for field in numeric_fields:
        if field in data:
            if isinstance(data[field], (np.integer, np.floating)):
                data[field] = float(data[field]) if isinstance(data[field], np.floating) else int(data[field])
                print(f"[Analytics Pipeline] Converted {field} from numpy type to Python type for {stream_id}")
    
    return True

def create_empty_analytics_data(stream_id):
    """Creates empty analytics data structure for error cases."""
    try:
        # Get ROI data for the stream
        rois_for_stream = stream_rois.get(str(stream_id), {})
        roi_zones = len(rois_for_stream) if rois_for_stream else 0
        
        # Create empty heatmap
        empty_heatmap = generate_heatmap([], map_size=(500, 500))
        _, jpeg_heatmap = cv2.imencode('.jpg', empty_heatmap)
        heatmap_b64 = base64.b64encode(jpeg_heatmap).decode('utf-8')
        
        # Create empty BEV visualization
        empty_bev = create_bev_visualization([], [])
        _, jpeg_bev = cv2.imencode('.jpg', empty_bev)
        bev_b64 = base64.b64encode(jpeg_bev).decode('utf-8')
        
        data = {
            "bev_data": {"points": [], "roi_polygons": []},
            "heatmap_image": heatmap_b64,
            "bev_visualization": bev_b64,
            "crowd_alert": False,
            "crowd_density": 0.0,
            "crowd_count_in_roi": 0,
            "person_count": 0,
            "vehicle_count": 0,
            "safety_alerts": 0,
            "fire_alerts": 0,
            "roi_zones": roi_zones,
            "roi_data": rois_for_stream,
            "detections": [],
            "zones": [],
            "timestamp": time.time(),
            "stream_id": stream_id
        }
        
        if validate_analytics_data(data, stream_id):
            return data
        else:
            return create_fallback_data(stream_id)
            
    except Exception as e:
        print(f"[Analytics Pipeline] Error creating empty data for {stream_id}: {e}")
        return create_fallback_data(stream_id)

def create_fallback_data(stream_id):
    """Creates minimal fallback data when all else fails."""
    return {
        "bev_data": {"points": [], "roi_polygons": []},
        "heatmap_image": "",
        "bev_visualization": "",
        "crowd_alert": False,
        "crowd_density": 0.0,
        "crowd_count_in_roi": 0,
        "person_count": 0,
        "vehicle_count": 0,
        "safety_alerts": 0,
        "fire_alerts": 0,
        "roi_zones": 0,
        "roi_data": {},
        "detections": [],
        "zones": [],
        "timestamp": time.time(),
        "stream_id": stream_id
    }

def run_analytics_pipeline(stream_id, tracks):
    """Main pipeline for processing tracks for advanced analytics."""
    try:
        track_count = len(tracks) if hasattr(tracks, '__len__') else (tracks.size if hasattr(tracks, 'size') else 0)
        
        # Validate input data
        if tracks is None or (hasattr(tracks, 'size') and tracks.size == 0) or len(tracks) == 0:
            # Still return data with empty tracks for the dashboard
            empty_data = create_empty_analytics_data(stream_id)
            empty_data['timestamp'] = time.time()
            empty_data['stream_id'] = stream_id
            return empty_data
        
        h_matrix = get_homography_matrix(stream_id)
        
        # Get ROI data regardless of homography
        rois_for_stream = stream_rois.get(str(stream_id), {})
        roi_zones = len(rois_for_stream) if rois_for_stream else 0
        
    except Exception as e:
        print(f"[Analytics Pipeline] Error in initialization for {stream_id}: {e}")
        return create_empty_analytics_data(stream_id)
    
    if h_matrix is None:
        try:
            # Generate basic heatmap even without homography based on track positions
            basic_points = []
            for track in tracks:
                try:
                    x1, y1, x2, y2 = map(int, track[:4])
                    # Use center of bounding box scaled to heatmap size
                    center_x = ((x1 + x2) / 2) * (500 / FRAME_W)
                    center_y = ((y1 + y2) / 2) * (500 / FRAME_H)
                    basic_points.append([center_x, center_y])
                except (ValueError, IndexError) as e:
                    print(f"[Analytics Pipeline] Error processing track {track}: {e}")
                    continue
            
            print(f"[Analytics Pipeline] Generated {len(basic_points)} basic points")
            
            # Generate heatmap from basic points using improved function
            basic_heatmap = generate_heatmap(basic_points, map_size=(500, 500), person_radius=20, blur_kernel=51, intensity_scale=1.2)
            _, jpeg_heatmap = cv2.imencode('.jpg', basic_heatmap)
            heatmap_b64 = base64.b64encode(jpeg_heatmap).decode('utf-8')
            
            # Create basic BEV visualization
            basic_bev = create_bev_visualization(basic_points, [])
            _, jpeg_bev = cv2.imencode('.jpg', basic_bev)
            bev_b64 = base64.b64encode(jpeg_bev).decode('utf-8')
            
            # Enhanced analytics data for advanced dashboard
            detections = []
            for track in tracks:
                try:
                    x1, y1, x2, y2 = map(int, track[:4])
                    track_id = int(track[4])
                    confidence = float(track[5])
                    detections.append({
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "track_id": track_id,
                        "confidence": confidence
                    })
                except (ValueError, IndexError):
                    continue

            # Enhanced zones data
            zones = []
            for roi_name, polygon_coords in rois_for_stream.items():
                zones.append({
                    "name": roi_name,
                    "points": [{"x": x, "y": y} for x, y in polygon_coords]
                })

            analytics_data = {
                "bev_data": {"points": basic_points, "roi_polygons": []},
                "heatmap_image": heatmap_b64,
                "bev_visualization": bev_b64,
                "crowd_alert": False,
                "crowd_density": 0.0,
                "crowd_count_in_roi": 0,
                "person_count": track_count,
                "vehicle_count": 0,
                "safety_alerts": 0,
                "fire_alerts": 0,
                "roi_zones": roi_zones,
                "roi_data": rois_for_stream,
                # Enhanced data for advanced dashboard
                "detections": detections,
                "zones": zones,
                "timestamp": time.time(),
                "stream_id": stream_id
            }
            
            # Add timeline data collection
            add_timeline_data(stream_id, track_count, 0.0)
            
            return analytics_data
        except Exception as e:
            print(f"[Analytics Pipeline] Error in basic processing for {stream_id}: {e}")
            return create_empty_analytics_data(stream_id)

    try:
        
        # Process world points
        world_points = []
        for track in tracks:
            try:
                x1, y1, x2, y2 = map(int, track[:4])
                bottom_center = ((x1 + x2) / 2, y2)
                world_points.append(bottom_center)
            except (ValueError, IndexError) as e:
                print(f"[Analytics Pipeline] Error processing track {track}: {e}")
                continue

        
        # Transform to BEV
        bev_points = transform_points_to_bev(world_points, h_matrix)

        # Process ROI polygons
        bev_rois = []
        rois_for_stream = stream_rois.get(str(stream_id), {})
        if isinstance(rois_for_stream, dict):
            for roi_name, polygon_coords in rois_for_stream.items():
                try:
                    bev_roi_poly = transform_points_to_bev(polygon_coords, h_matrix)
                    if bev_roi_poly:
                        bev_rois.append(bev_roi_poly)
                        print(f"[Analytics Pipeline] Processed ROI {roi_name} with {len(bev_roi_poly)} points")
                except Exception as e:
                    print(f"[Analytics Pipeline] Error processing ROI {roi_name}: {e}")
                    continue
        
        
        # Generate visualizations
        heatmap_image = generate_heatmap(bev_points)
        _, jpeg_heatmap = cv2.imencode('.jpg', heatmap_image)
        heatmap_b64 = base64.b64encode(jpeg_heatmap).decode('utf-8')
        
        # Create BEV visualization
        bev_visualization = create_bev_visualization(bev_points, bev_rois)
        _, jpeg_bev = cv2.imencode('.jpg', bev_visualization)
        bev_b64 = base64.b64encode(jpeg_bev).decode('utf-8')

        # Crowd detection
        crowd_alert = False
        max_density = 0.0
        total_crowd_count = 0
        if bev_rois:
            for i, bev_poly in enumerate(bev_rois):
                try:
                    is_crowded, count, density = detect_crowd(bev_points, bev_poly)
                    total_crowd_count += count
                    max_density = max(max_density, float(density))
                    if is_crowded:
                        crowd_alert = True
                        break  # If any ROI is crowded, set the alert and stop checking
                except Exception as e:
                    print(f"[Analytics Pipeline] Error in crowd detection for ROI {i}: {e}")
                    continue

        # Enhanced analytics data for advanced dashboard
        detections = []
        for track in tracks:
            try:
                x1, y1, x2, y2 = map(int, track[:4])
                track_id = int(track[4])
                confidence = float(track[5])
                detections.append({
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "track_id": track_id,
                    "confidence": confidence
                })
            except (ValueError, IndexError):
                continue

        # Enhanced zones data
        zones = []
        for roi_name, polygon_coords in rois_for_stream.items():
            zones.append({
                "name": roi_name,
                "points": [{"x": x, "y": y} for x, y in polygon_coords]
            })

        analytics_data = {
            "bev_data": {
                "points": bev_points,
                "roi_polygons": bev_rois
            },
            "heatmap_image": heatmap_b64,
            "bev_visualization": bev_b64,
            "crowd_alert": crowd_alert,
            "crowd_density": float(max_density),
            "crowd_count_in_roi": total_crowd_count,
            "person_count": track_count,
            "vehicle_count": 0,  # Will be updated by vehicle detection
            "safety_alerts": 0,  # Will be updated by safety detection
            "fire_alerts": 0,    # Will be updated by fire detection
            "roi_zones": roi_zones,
            "roi_data": rois_for_stream,
            # Enhanced data for advanced dashboard
            "detections": detections,
            "zones": zones,
            "timestamp": time.time(),
            "stream_id": stream_id
        }
        
        # Add timeline data collection
        add_timeline_data(stream_id, track_count, float(max_density))
        
        # Validate the final data before returning
        if validate_analytics_data(analytics_data, stream_id):
            return analytics_data
        else:
            print(f"[Analytics Pipeline] Data validation failed for {stream_id}, returning empty data")
            return create_empty_analytics_data(stream_id)
        
    except Exception as e:
        print(f"[Analytics Pipeline] Critical error in homography processing for {stream_id}: {e}")
        import traceback
        traceback.print_exc()
        return create_empty_analytics_data(stream_id)

# Timeline data storage for detection analytics
timeline_data = {}  # {stream_id: [{"timestamp": time, "person_count": count, "crowd_density": density}]}
MAX_TIMELINE_POINTS = 1000  # Keep last 1000 data points per stream

def add_timeline_data(stream_id, person_count, crowd_density):
    """Add a data point to the timeline for a stream."""
    global timeline_data
    
    if stream_id not in timeline_data:
        timeline_data[stream_id] = []
    
    current_time = time.time()
    timeline_data[stream_id].append({
        "timestamp": current_time,
        "person_count": person_count,
        "crowd_density": crowd_density
    })
    
    # Keep only the last MAX_TIMELINE_POINTS entries
    if len(timeline_data[stream_id]) > MAX_TIMELINE_POINTS:
        timeline_data[stream_id] = timeline_data[stream_id][-MAX_TIMELINE_POINTS:]

def get_timeline_data(stream_id, hours_back=24):
    """Get timeline data for a stream within the specified time range."""
    if stream_id not in timeline_data:
        return []
    
    current_time = time.time()
    cutoff_time = current_time - (hours_back * 3600)  # Convert hours to seconds
    
    # Filter data within the time range
    filtered_data = [
        point for point in timeline_data[stream_id]
        if point["timestamp"] >= cutoff_time
    ]
    
    return filtered_data

def get_detection_peaks(stream_id, hours_back=24, min_peak_threshold=5):
    """Get detection peaks (high activity periods) for a stream."""
    timeline = get_timeline_data(stream_id, hours_back)
    if not timeline:
        return []
    
    # Calculate average person count
    avg_count = sum(point["person_count"] for point in timeline) / len(timeline)
    
    # Find peaks (periods with count significantly above average)
    peaks = []
    for point in timeline:
        if point["person_count"] >= max(min_peak_threshold, avg_count * 1.5):
            peaks.append({
                "timestamp": point["timestamp"],
                "person_count": point["person_count"],
                "crowd_density": point["crowd_density"],
                "time_str": time.strftime("%H:%M:%S", time.localtime(point["timestamp"]))
            })
    
    return peaks

# Initial load
load_homography_maps()
# Ensure rois.json is loaded. This might need to be called from main.py at startup.
# read_rois_json(ROIS_JSON_PATH) # This is now called from roi_utils.py
