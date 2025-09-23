import os, time, threading, base64, json, cv2
from ultralytics import YOLO
import sys
# Ensure these paths are correct for your environment
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append("/home/quadro/boxmot")
from config import FRAME_W, FRAME_H

from boxmot.tracker_zoo import create_tracker, get_tracker_config
from collecter import global_frame_queue ,get_dynamic_batch # Assuming global_frame_queue is defined here
from webhook import send_webhook # Assuming send_webhook is defined here
import queue
from collections import defaultdict, deque # Use deque for fixed-size history for FPS
import numpy as np
from database import store_capture_data
# from face_crap import save_crop_with_face_check # Re-evaluate if this is still needed or if it's integrated below
import json
from pathlib import Path
import torch # Required for torch.no_grad()
import os
import time
import cv2
from ultralytics import YOLO
from vachile_deduction import run_vehicle_model 
from roi_utils import is_any_roi, read_rois_json, ROIS_JSON_PATH
from tracker_analisis import run_analytics_pipeline
face_model = YOLO("yolov8n-face-lindevs.pt") # Load your face detection model

# --- Global Variables ---
safty_model_path="/mnt/additional-disk/boxmot/src2/safty/safty/weights/best.pt"
SETTINGS_FILE = Path("/mnt/additional-disk/boxmot/stream_settings.json")
MODEL_AND_TRACKER_SELECTION=Path("/mnt/additional-disk/boxmot/model_and_tracker_selection.json")
fire_model_path = YOLO("/mnt/additional-disk/boxmot/src2/fire-and-smoke-finetuned/fire-and-smoke-finetuned/weights/fire-smoke-finetuned.pt")
vehicle_best_conf_by_track = {}
trackers_lock = threading.Lock()
trackers = {}
tracker_threads = {}
# stream_rois is populated by read_rois_json
stream_rois = {}
filepath="/mnt/additional-disk/boxmot/rois.json" # Path to your ROIs JSON file
broadcast_queues = {"default": queue.Queue(maxsize=400)}
# MODIFIED: Use deque for frame_times for efficient fixed-size history
frame_times = defaultdict(lambda: deque(maxlen=30))
model_cache = {} # Cache for loaded YOLO models (for run_inference)
CAPTURE_COOLDOWN_SECONDS = 4.0 
# --- Placeholder for src.config.FRAME_W, FRAME_H ---
# Ensure these are defined either in src/config.py or directly here

# # --- Preprocessing (CLAHE + Gamma) ---
# # Create a CLAHE object once and a gamma LUT for fast per-frame processing
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_GAMMA = 1.1
LOOK_UP = np.array([((i / 255.0) ** (1.0 / _GAMMA)) * 255 for i in range(256)], dtype=np.uint8)
ENABLE_PREPROC = False  # Gate heavy preprocessing by default

# --- Helper Functions ---

def get_setting(key, default=None):
    if MODEL_AND_TRACKER_SELECTION.exists():
        try:
            data = json.loads(MODEL_AND_TRACKER_SELECTION.read_text())
            return data.get(key, default)
        except Exception as e:
            print(f"[ERROR] Failed to read setting from {MODEL_AND_TRACKER_SELECTION}: {e}")
            return default
    return default




# --- MODIFIED: save_crop_with_watermark to correctly use a crop and re-enable face check ---
def save_crop_with_watermark(frame, box, filename, roi_name=None):
    # print("save_crop_with_watermark")
    # Extract the crop from the frame based on the bounding box
    x1, y1, x2, y2 = box
    crop = frame[y1:y2, x1:x2].copy() # Ensure it's a copy to avoid modifying original frame slice

    # crop_to_save = save_crop_with_face_check(crop, (0, 0, crop.shape[1], crop.shape[0])) # Pass crop itself
    # if crop_to_save is None:
    #     print(f"[INFO] save_crop_with_watermark: Face check failed for crop, not saving.")
    #     return None
    # else:
    #     crop = crop_to_save # Use the processed crop

    if crop.shape[0] == 0 or crop.shape[1] == 0:
        print(f"[WARNING] Attempted to save an empty crop for {filename}.")
        return None

    # Add watermark (filename and ROI name) to the crop
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    color = (255, 255, 255)
    thickness = 1
    margin = 10
    
    text = os.path.basename(filename)
    if roi_name:
        text = f"{text} ({roi_name})"

    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = margin
    y = crop.shape[0] - margin # Position text at bottom of the *crop*
    
    # Create an overlay on the crop itself
    overlay = crop.copy()
    cv2.putText(overlay, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    # Blend overlay with the original crop
    cv2.addWeighted(overlay, 0.8, crop, 0.2, 0, crop) # Apply watermark to 'crop'

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    cv2.imwrite(filename, crop) # Save the watermarked crop
    # print(f"[INFO] Saved image: {filename}")
    return crop # Return the watermarked crop


def stop_all_trackers():
    """Signal all tracker threads to stop and clear trackers dict."""
    global trackers, tracker_threads
    for stream_id, thread in tracker_threads.items():
        pass
    trackers.clear()
    tracker_threads.clear()

def clear_broadcast_queues(broadcast_queues):
    """Clear all broadcast queues."""
    for q in broadcast_queues.values():
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break

CONF_THRESH = 0.20
VAR_THRESH = 20       # variance threshold for texture
FLOW_THRESH = 0.5     # motion threshold for optical flow

# Optical flow state
prev_gray = None

def is_real_smoke(frame, box, prev_gray, var_thresh=VAR_THRESH, flow_thresh=FLOW_THRESH):
    """Check ROI for texture (variance) + motion (optical flow)."""
    x1, y1, x2, y2 = map(int, box)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return False

    # ----- 1. Texture Check (variance) -----
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    variance = np.var(gray)
    if variance < var_thresh:
        return False  # too flat, likely background

    # ----- 2. Optical Flow Check -----
    if prev_gray is None:
        return True  # cannot check motion on first frame

    prev_roi = prev_gray[y1:y2, x1:x2]
    if prev_roi.shape != gray.shape:
        return True  # shape mismatch skip flow check

    flow = cv2.calcOpticalFlowFarneback(prev_roi, gray,
                                        None, 0.5, 3, 15, 3, 5, 1.2, 0)

    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    mean_motion = np.mean(mag)

    return mean_motion > flow_thresh


import os
import cv2
from datetime import datetime

def detect_fire_smoke(frame, fire_conf=0.20, save_dir="firededuction"):
    """
    YOLO detection with post-filtering and saves frames with detections.
    
    Args:
        frame: Input image frame
        fire_conf: Confidence threshold for fire detection (default: 0.20)
        save_dir: Directory to save detected frames (default: "safty_detections")
        
    Returns:
        list: List of detections in format [(label, conf, (x1, y1, x2, y2))]
    """
    global prev_gray
    print("[FIRE YOLO] Running inference...")
    results = fire_model_path.predict(frame, conf=CONF_THRESH, imgsz=960, verbose=True)

    detections = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = fire_model_path.names[cls_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_name = fire_model_path.names[int(cls_id)]
            if cls_name == "fire" and conf < fire_conf:
                continue
            # Apply smoke filtering if class == smoke
            if label == "smoke":
                if not is_real_smoke(frame, (x1, y1, x2, y2), prev_gray):
                    continue  # reject false positive
            
            detections.append((label, conf, (x1, y1, x2, y2)))
    
    # Save frame if detections were found
    if detections and save_dir:
        # Create save directory if it doesn't exist
        os.makedirs(save_dir, exist_ok=True)
        
        # Generate timestamp for filename
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        filename = os.path.join(save_dir, f"fire_{timestamp}.jpg")
        
        # Draw detections on frame
        for label, conf, (x1, y1, x2, y2) in detections:
            color = (0, 0, 255) if label == "fire" else (0, 255, 0)  # Red for fire, Green for smoke
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Save the frame
        cv2.imwrite(filename, frame)
        print(f"[FIRE YOLO] Saved detection to {filename}")

    # Update optical flow history
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    return detections

def run_safety_model(frames, model_path=safty_model_path, conf=0.20,iou=0.5, imgsz=960,save_dir="safty_detections"):
    print("[SAFETY MODEL] Running inference...")
    os.makedirs(save_dir, exist_ok=True)
    try:
        safety_model = YOLO(model_path)
        results = safety_model(frames, conf=conf, iou=iou, verbose=False,half=True, imgsz=imgsz)
        filtered_results = []
        
        for idx, result in enumerate(results):
            if result.boxes is not None and len(result.boxes) > 0:
                # Filter out person class (class 0)
                if hasattr(result.boxes, 'cls') and result.boxes.cls is not None:
                    keep_mask = result.boxes.cls != 0  # Keep only non-person detections
                    result.boxes = result.boxes[keep_mask]
                
                if len(result.boxes) > 0:  # Only process if there are detections left after filtering
                    annotated_frame = result.plot()
                    timestamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime(time.time() + 19800))
                    filename = os.path.join(save_dir, f"safety_{timestamp}_{idx}.jpg")
                    cv2.imwrite(filename, annotated_frame)
                    print(f"[SAFETY MODEL] Saved detection frame: {filename}")
                    filtered_results.append(result)
                else:
                    print(f"[SAFETY MODEL] No relevant detections in frame {idx} after filtering")
                    filtered_results.append(None)
            else:
                print(f"[SAFETY MODEL] No detections in frame {idx}")
                filtered_results.append(None)
                
        return filtered_results
    except Exception as e:
        print(f"[FIRE YOLO] Inference error: {e}")
        return []    
        
# def run_secondary_yolo_model(frames, model_path=fire_model_path, conf=0.20,iou=0.5, imgsz=960,save_dir="fire_detections"):
#     print("[FIRE YOLO] Running inference...")
#     os.makedirs(save_dir, exist_ok=True)
#     try:
#         fire_model = YOLO(model_path)
#         fire_results = fire_model(frames, conf=conf,iou=iou, verbose=False,imgsz=imgsz)
#         for idx, result in enumerate(fire_results):
#             if result.boxes is not None and len(result.boxes) > 0:
#                 annotated_frame = result.plot()
#                 timestamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime(time.time() + 19800))
#                 filename = os.path.join(save_dir, f"fire_{timestamp}_{idx}.jpg")
#                 cv2.imwrite(filename, annotated_frame)
#                 print(f"[FIRE YOLO] Saved detection frame: {filename}")
#             else:
#                 print(f"[FIRE YOLO] No detection in frame {idx}")
#         return fire_results
#     except Exception as e:
#         print(f"[FIRE YOLO] Inference error: {e}")
#         return []


# # # Cached vehicle-enabled map loader
# _veh_cache = {"mtime": None, "map": {}}
# def get_vehicle_enabled_map():
#     try:
#         if not SETTINGS_FILE.exists():
#             return {}
#         mtime = SETTINGS_FILE.stat().st_mtime
#         if _veh_cache["mtime"] == mtime:
#             return _veh_cache["map"]
#         data = json.loads(SETTINGS_FILE.read_text())
#         veh = data.get("vehicle_enabled", {}) if isinstance(data, dict) else {}
#         if not isinstance(veh, dict):
#             veh = {}
#         _veh_cache["mtime"] = mtime
#         _veh_cache["map"] = veh
#         return veh
#     except Exception:
#         return _veh_cache.get("map", {})

# def is_vehicle_enabled(stream_id):
#     veh_map = get_vehicle_enabled_map()
#     # stream_id can be stringified key; align types as strings
#     return bool(veh_map.get(str(stream_id), False))
# MODIFIED: load_model to handle various extensions robustly

def load_model(model_name_or_path):
    # Check if the model_name_or_path already contains a common extension
    common_extensions = ['.pt', '.engine', '.onnx', '.tflite','.trt']
    has_extension = any(model_name_or_path.endswith(ext) for ext in common_extensions)

    final_path = model_name_or_path
    if not has_extension:
        # If no extension, append .pt by default.
        # This assumes your models without explicit extensions are .pt files.
        final_path = f"{model_name_or_path}.pt" 

    if final_path not in model_cache:
        try:
            model_cache[final_path] = YOLO(final_path,task="detect")
            print(f"[INFO] Loaded model: {final_path}")
        except Exception as e:
            print(f"[ERROR] Failed to load model {final_path}: {e}")
            raise # Re-raise to stop execution if a critical model can't be loaded
    return model_cache[final_path]

# MODIFIED: Ensure run_inference uses the correct model name/path
def run_inference(frames, model_name):
    model = load_model(model_name)
    
    # Process frames in fixed batches of 16
    batch_size = 16
    results = []
    
    # Pad frames if needed to make it divisible by batch_size
    original_length = len(frames)
    if len(frames) % batch_size != 0:
        padding_needed = batch_size - (len(frames) % batch_size)
        # Duplicate the last frame to pad the batch
        frames = frames + [frames[-1]] * padding_needed
    
    # Process in batches of exactly batch_size
    for i in range(0, len(frames), batch_size):
        batch = frames[i:i + batch_size]
        try:
            # Run inference on the current batch with lower confidence for better detection
            batch_results = model(batch, conf=0.25, iou=0.10, device='cuda:0', half=True, verbose=False)
            
            # If batch_results is a generator, convert to list
            if hasattr(batch_results, '__iter__') and not isinstance(batch_results, list):
                batch_results = list(batch_results)
            
            # Ensure we got results for all frames in this batch
            if len(batch_results) != batch_size:
                print(f"[WARNING] Mismatch in batch {i//batch_size}: Expected {batch_size} results, got {len(batch_results) if batch_results else 0}")
                # If we got partial results, pad with None
                if batch_results:
                    batch_results = batch_results + [None] * (batch_size - len(batch_results))
                else:
                    batch_results = [None] * batch_size
            
            results.extend(batch_results)
            
        except Exception as e:
            print(f"[ERROR] Error processing batch {i//batch_size}: {str(e)}")
            # If we encounter an error, add None for each frame in the failed batch
            results.extend([None] * batch_size)
    
    # Return only the results for the original frames (remove padding)
    return results[:original_length]


def run_tracking(tracker_type, stream_ids, frames, results, track_data_dict):
    frame_tracks = {}
    now = time.time()
    for stream_id, frame, result in zip(stream_ids, frames, results):
        # Ensure frame is contiguous for OpenCV operations and tracker
        frame = np.ascontiguousarray(frame.copy())

        if stream_id not in trackers:
            # Ensure create_tracker is imported from boxmot or your utility
            # from boxmot import create_tracker # Example import
            trackers[stream_id] = create_tracker(
                tracker_type=tracker_type,
                tracker_config=get_tracker_config(tracker_type),
                reid_weights="weights/mobilenetv2_x1_4_dukemtmcreid.pt",
                device="cuda:0")

        tracker = trackers[stream_id]
        # Person only (assuming class 0 is person)
        result.boxes = result.boxes[result.boxes.cls == 0]
        # Detections in (x1, y1, x2, y2, conf, cls) format
        detections = result.boxes.data.cpu().numpy()

        # Ensure detections are in the correct format (n, 6) where columns are: x1, y1, x2, y2, conf, cls
        if detections.size > 0 and detections.shape[1] == 6:
            pass
        elif detections.size > 0 and detections.shape[1] == 5:
            # If we have 5 columns, assume it's x1,y1,x2,y2,conf and add a class column
            detections = np.column_stack((detections, np.zeros((detections.shape[0], 1))))
        elif detections.size == 0: # Explicitly handle empty detections early
            detections = np.empty((0, 6)) # Ensure it's a 2D empty array

        try:
            if detections.size > 0:
                raw_tracks_output = tracker.update(detections, frame)

                # --- MODIFIED SECTION START ---
                # Ensure the output from tracker.update is always a 2D numpy array
                if raw_tracks_output is None or (isinstance(raw_tracks_output, np.ndarray) and raw_tracks_output.size == 0):
                    tracks = np.empty((0, 8)) # Boxmot often returns 8 columns (x1,y1,x2,y2,track_id,conf,cls,ind)
                else:
                    tracks = np.array(raw_tracks_output)

                    if tracks.ndim == 1:
                        # This means it returned a single track as 1D array, or an empty (0,)
                        # If it's truly empty like (0,), ensure it becomes (0, N)
                        if tracks.size == 0:
                            # A common output for no tracks might be an empty list or np.array(0,)
                            # If so, force it to be a 2D array with 0 rows
                            tracks = np.empty((0, 8)) # Assuming 8 columns for Boxmot output
                        else:
                            # It's a single track returned as 1D array, needs to be 2D
                            tracks = tracks[np.newaxis, :]

                # After the above, 'tracks' should always be 2D, even if empty (0, N)
                if tracks.ndim != 2:
                    print(f"[{stream_id}] WARNING: Tracks still not 2D after handling: {tracks.shape}. Forcing to empty.")
                    tracks = np.empty((0, 8)) # Fallback

                # Boxmot trackers often return 8 columns: x1,y1,x2,y2,track_id,conf,cls,ind
                # Your code expects at least 6: x1,y1,x2,y2,ID,conf
                if tracks.shape[1] < 6 and tracks.shape[0] > 0: # Only if there are actual tracks
                    print(f"[{stream_id}] WARNING: Tracks has fewer than 6 columns: {tracks.shape}. Padding.")
                    pad_cols = 6 - tracks.shape[1]
                    tracks = np.hstack([tracks, np.zeros((tracks.shape[0], pad_cols))])
                elif tracks.shape[1] >= 6 and tracks.shape[0] > 0:
                    tracks = tracks[:, :6]  # Truncate to first 6 columns if longer and non-empty
                elif tracks.shape[0] == 0:
                    tracks = np.empty((0, 6)) # If empty, ensure it's (0, 6) for consistency

                # --- MODIFIED SECTION END ---

            else: # Detections.size == 0
                tracks = np.empty((0, 6)) # No detections, so no tracks

        except Exception as e:
            print(f"[{stream_id}] Tracker update failed: {e}")
            tracks = np.empty((0, 6))

        frame_tracks[stream_id] = (frame, tracks, now)
    return frame_tracks
    
 # MODIFIED: render_and_send for capture cooldown and webhook args
def render_and_send(frame_tracks, track_data_dict, broadcast_queues, analytics_broadcast_queues=None):
     global frame_times, face_model, CAPTURE_COOLDOWN_SECONDS
     timing_stats = defaultdict(lambda: {'total_frames': 0, 'total_time': 0.0})
     render_start_time = time.time()
   
     for stream_id, (frame, tracks, now) in frame_tracks.items():
         stream_start_time = time.time()
         person_count = len(tracks)
         track_data = track_data_dict.setdefault(stream_id, {})
         frame = np.ascontiguousarray(frame)
       
         # Track processing timing
         track_processing_start = time.time()
         for track in tracks:
             x1, y1, x2, y2 = map(int, track[:4])
             track_id = int(track[4])
             conf = float(track[5])
             duration = now - track_data.get(track_id, {}).get('start_time', now)
             track_data.setdefault(track_id, {
                 'start_time': now,
                 'last_seen': now,
                 'images': [],
                 'conf_history': [],
                 'best_conf': 0.0,
                 'last_capture_time': 0.0
             })
             cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            #  print(f"[TRACK-DEBUG] stream_id={stream_id}, track_id={track_id}, bbox=({x1},{y1},{x2},{y2}), center=({cx},{cy})")
             roi_name = is_any_roi(stream_id, (cx, cy))
            #  print(f"[TRACK-DEBUG] stream_id={stream_id}, track_id={track_id}, roi_name={roi_name}")

             cooldown_check = now - track_data[track_id]['last_capture_time']
            #  print(f"[TRACK-DEBUG] track_id={track_id}, time_since_capture={cooldown_check:.2f}s, cooldown={CAPTURE_COOLDOWN_SECONDS}s")

             if roi_name is not None and (cooldown_check >= CAPTURE_COOLDOWN_SECONDS):
                 # print(f"[DEBUG] CAPTURE TRIGGERED for track_id={track_id} in roi={roi_name}") # DEBUG
                 person_crop = frame[y1:y2, x1:x2]
                 # Run face detection on the crop
                #  results = face_model(person_crop, conf=0.25,iou=0.15,verbose=False,half=True)
                #  faces = results[0].boxes if hasattr(results[0], 'boxes') else []
                #  if faces is None or len(faces) == 0:
                #      continue  # No face detected, skip saving
                 # Create separate folder for each stream_id/cam
                 stream_folder = f"captures/stream_{stream_id}"
                 os.makedirs(stream_folder, exist_ok=True)
                 filename_timestamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime(now + 19800))
                 duration_seconds = int(duration)
                 img_path = f"{stream_folder}/{filename_timestamp}-{track_id}-{roi_name}-{duration_seconds}s.jpg"
                 crop_with_watermark_result = save_crop_with_watermark(frame, (x1, y1, x2, y2), img_path, roi_name=roi_name)
                 if crop_with_watermark_result is None:
                     continue
                 data = track_data[track_id]
                 data['images'].append(img_path)
                 data['conf_history'].append(conf)
                 data['best_conf'] = conf
                 data['last_capture_time'] = now
                #  if conf >= 0.70:
                #      threading.Thread(target=send_webhook,
                #                      args=(track_id, conf, int(duration), data['images'], roi_name, x1, y1, x2, y2),
                #                      daemon=True).start()
                 # -------- ------- store in database ---------------
               
                 timestamp_str = time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(now + 19800))
                 store_capture_data(
                     stream_id=stream_id,
                     track_id=track_id,
                     roi_name=roi_name,
                     confidence=conf,
                     duration=duration_seconds,
                     image_path=img_path,
                     timestamp=timestamp_str,
                     x1=x1,
                     y1=y1,
                     x2=x2,
                     y2=y2
                 )
             # ----------------- end of store in database -----------------
               
             track_data[track_id]['last_seen'] = now
             color = (0, 255, 0) if conf > 0.7 else (255, 0, 0)
             cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)  # Thinner rectangle
             label = f"ID:{track_id}"  # Simplified label
             cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
         track_processing_time = time.time() - track_processing_start
       
         # FPS calculation timing
         fps_calc_start = time.time()
         frame_times[stream_id].append(time.time())
         stream_fps = 0
         if len(frame_times[stream_id]) > 1:
             diffs = np.diff(frame_times[stream_id])
             if len(diffs) > 0 and np.mean(diffs) > 0:
                 stream_fps = 1 / np.mean(diffs)
         fps_calc_time = time.time() - fps_calc_start
         # Encoding timing (downscale for UI + lower quality)
         encode_start = time.time()
         try:
             display = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
         except Exception:
             display = frame
         _, jpeg = cv2.imencode('.jpg', display, [int(cv2.IMWRITE_JPEG_QUALITY), 40])
         encode_time = time.time() - encode_start
         # Message creation timing
         msg_create_start = time.time()
         msg = json.dumps({
             "stream_id": stream_id,
             "image": base64.b64encode(jpeg).decode(),
             "fps": round(stream_fps, 1),
             "person_count": person_count
         })
         msg_create_time = time.time() - msg_create_start
         # Queue operations timing
         queue_start = time.time()
         q = broadcast_queues.get("default")
         if q:
             try:
                q.put_nowait(msg)
             except queue.Full:
                try:
                    q.get_nowait()   # drop oldest
                except queue.Empty:
                    pass             # nothing to drop
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    # if still full after drop, just skip
                    print(f"[RENDER_DEBUG] [{stream_id}] UI queue still full, skipping frame")
         else:
             print(f"[RENDER_DEBUG] [{stream_id}] No broadcast queue found!")
         queue_time = time.time() - queue_start
         stream_total_time = time.time() - stream_start_time
         timing_stats[stream_id]['total_frames'] += 1
         timing_stats[stream_id]['total_time'] += stream_total_time
         # --- NEW: Always send to analytics, even if no detections ---
         if analytics_broadcast_queues is not None:
             # Ensure a queue exists for this stream. The tracker is the producer, so it's responsible for creating it.
             if stream_id not in analytics_broadcast_queues:
                 analytics_broadcast_queues[stream_id] = queue.Queue(maxsize=100)
             
             try:
                 analytics_data = run_analytics_pipeline(stream_id, tracks)
                 analytics_data['image'] = base64.b64encode(jpeg).decode('utf-8')
                 
                 # Put data into the queue, dropping the oldest if full
                 q = analytics_broadcast_queues[stream_id]
                 if q.full():
                     try:
                         q.get_nowait()  # remove oldest item
                     except queue.Empty:
                         pass
                 q.put_nowait(analytics_data)
                 # Analytics data queued successfully
             except Exception as e:
                 print(f"[RENDER_DEBUG] [{stream_id}] Failed to send analytics data: {e}")
         # Only log every 50 frames to reduce noise
         if timing_stats[stream_id]['total_frames'] % 50 == 0:
             if timing_stats[stream_id]['total_frames'] % 100 == 0:
                 avg_render_time = timing_stats[stream_id]['total_time'] / timing_stats[stream_id]['total_frames']
   
     total_render_time = time.time() - render_start_time
#   ROI Polygon Utilities (from previous updates, included for completeness) ---

def run_yolo_batch(broadcast_queues, analytics_broadcast_queues):
    """Optimized YOLO batch processing with intelligent frame sampling and better organization."""
    model_name = get_setting("model", "yolov8n.pt")
    tracker_type = get_setting("tracker", "deepocsort")
    track_data_dict = {}
    
    # Per-stream frame counters and timing
    stream_timers = {}
    stream_frame_counts = {}
    last_processing_time = {}
    
    # Configuration
    MAX_BATCH_SIZE = 8  # Reduced from 16 for better performance
    MIN_PROCESSING_INTERVAL = 2.0  # Minimum seconds between processing same stream
    MAX_FRAMES_PER_STREAM = 3  # Max frames per stream per batch

    print(f"[YOLO] Initializing with model: {model_name}, tracker: {tracker_type}")
    print(f"[YOLO] Batch config: max_size={MAX_BATCH_SIZE}, interval={MIN_PROCESSING_INTERVAL}s, max_per_stream={MAX_FRAMES_PER_STREAM}")

    # Load YOLO model once at startup
    try:
        _ = load_model(model_name)
    except Exception as e:
        print(f"[CRITICAL] Failed to load detection model '{model_name}': {e}")
        return

    read_rois_json(filepath)  # Load ROIs once

    while True:
        try:
            # Fetch batch with reduced size
            batch = get_dynamic_batch(global_frame_queue, max_batch_size=MAX_BATCH_SIZE, timeout=1.0)
            if not batch:
                time.sleep(0.05)  # Reduced sleep
                continue
                
            # Process batch with intelligent sampling
            stream_ids, frames = process_batch_items(batch)
            
            if not frames:
                continue

            try:
                # Run YOLO detection on optimized batch
                yolo_results = run_inference(frames, model_name)
                
                # Process vehicle detections (if any)
                process_vehicle_detections(stream_ids, frames, yolo_results)
                
                # Run tracking
                frame_tracks = run_tracking(tracker_type, stream_ids, frames, yolo_results, track_data_dict)
                
                # Render and send to UI and analytics (always)
                render_and_send(frame_tracks, track_data_dict, broadcast_queues, analytics_broadcast_queues)

            except Exception as e:
                print(f"[YOLO_BATCH] Error during processing: {e}")
                import traceback
                traceback.print_exc()

        except Exception as e:
            print(f"[YOLO_BATCH] Critical error in batch processing loop: {e}")
            continue


def process_batch_items(batch):
    """Process batch items and return valid stream_ids and frames with intelligent sampling."""
    stream_ids = []
    frames = []
    stream_frame_counts = {}
    
    for i, item in enumerate(batch):
        try:
            if not isinstance(item, (tuple, list)) or len(item) not in (2, 3):
                continue

            # Extract stream_id and frame
            if len(item) == 2:
                stream_id, frame_data = item
                timestamp = time.time()
            else:
                stream_id, timestamp, frame_data = item

            # Validate stream_id
            if not isinstance(stream_id, str):
                continue

            # Count frames per stream
            if stream_id not in stream_frame_counts:
                stream_frame_counts[stream_id] = 0
            
            # Limit frames per stream per batch
            if stream_frame_counts[stream_id] >= 3:
                continue

            # Process frame data
            frame = process_frame_data(frame_data)
            if frame is None:
                continue

            stream_ids.append(stream_id)
            frames.append(frame)
            stream_frame_counts[stream_id] += 1

        except Exception as e:
            
            continue

    return stream_ids, frames



def process_frame_data(frame_data):
    """Process frame data and return numpy array or None."""
    try:
        if isinstance(frame_data, np.ndarray):
            return frame_data.copy()
        elif isinstance(frame_data, bytes):
            if len(frame_data) < 100:
                return None
            np_arr = np.frombuffer(frame_data, np.uint8)
            expected_size = FRAME_W * FRAME_H * 3
            if len(np_arr) != expected_size:
                return None
            return np_arr.reshape((FRAME_H, FRAME_W, 3))
        else:
            return None
    except Exception:
        return None


def process_vehicle_detections(stream_ids, frames, yolo_results):
    """Process vehicle detections from YOLO results."""
    vehicle_classes = {2, 3, 5, 7}  # car, motorcycle, bus, truck
    veh_frames = []
    veh_stream_ids = []

    for idx, result in enumerate(yolo_results):
        if result is None or not hasattr(result, "boxes") or result.boxes is None:
            continue
            
        sid = stream_ids[idx]
        frame = frames[idx]
        
        try:
            classes = result.boxes.cls.cpu().numpy().astype(int)
            if any(c in vehicle_classes for c in classes):
                veh_stream_ids.append(sid)
                veh_frames.append(frame.copy())
        except Exception:
            continue

    # Process vehicle detections in background
    if veh_frames:
        threading.Thread(
            target=lambda: run_vehicle_model(veh_frames),
            daemon=True
        ).start()
