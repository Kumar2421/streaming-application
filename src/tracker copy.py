import os, time, threading, base64, json, cv2
# from ultralytics import YOLO
# import sys
# # Ensure these paths are correct for your environment
# sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# sys.path.append("/mnt/additional-disk/boxmot")
# from config import FRAME_W, FRAME_H

# from boxmot.tracker_zoo import create_tracker, get_tracker_config
# from collecter import global_frame_queue ,get_dynamic_batch # Assuming global_frame_queue is defined here
# from webhook import send_webhook # Assuming send_webhook is defined here
# import queue
# from collections import defaultdict, deque # Use deque for fixed-size history for FPS
# import numpy as np
# # from face_crap import save_crop_with_face_check # Re-evaluate if this is still needed or if it's integrated below
# import json
# from pathlib import Path
# import torch # Required for torch.no_grad()
# from database import store_capture_data

# vehicle_model = YOLO("/mnt/additional-disk/boxmot/weights/license-plate-finetune-v1m.pt")
# face_model = YOLO("yolov8n-face-lindevs.pt") # Load your face detection model

# # --- Preprocessing (CLAHE + Gamma) ---
# # Create a CLAHE object once and a gamma LUT for fast per-frame processing
# CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
# _GAMMA = 1.1
# LOOK_UP = np.array([((i / 255.0) ** (1.0 / _GAMMA)) * 255 for i in range(256)], dtype=np.uint8)
# ENABLE_PREPROC = False  # Gate heavy preprocessing by default

# # --- Global Variables ---
# SETTINGS_FILE = Path("/mnt/additional-disk/boxmot/stream_settings.json")
# MODEL_AND_TRACKER_SELECTION=Path("/mnt/additional-disk/boxmot/model_and_tracker_selection.json")

# trackers_lock = threading.Lock()
# trackers = {}
# tracker_threads = {}
# # stream_rois is populated by read_rois_json
# stream_rois = {}
# filepath="/mnt/additional-disk/boxmot/rois.json" # Path to your ROIs JSON file
# broadcast_queues = {"default": queue.Queue(maxsize=100)}
# # MODIFIED: Use deque for frame_times for efficient fixed-size history
# frame_times = defaultdict(lambda: deque(maxlen=30))
# model_cache = {} # Cache for loaded YOLO models (for run_inference)
# CAPTURE_COOLDOWN_SECONDS = 4.0 
# # --- Placeholder for src.config.FRAME_W, FRAME_H ---
# # Ensure these are defined either in src/config.py or directly here

# # Keep only the highest-confidence plate image per tracking ID
# vehicle_best_conf_by_track = {}


# # --- Helper Functions ---

# def get_setting(key, default=None):
#     if MODEL_AND_TRACKER_SELECTION.exists():
#         try:
#             data = json.loads(MODEL_AND_TRACKER_SELECTION.read_text())
#             return data.get(key, default)
#         except Exception:
#             print(f"[ERROR] Failed to read setting from {MODEL_AND_TRACKER_SELECTION}: ")
#             return default

# # Cached vehicle-enabled map loader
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
#     return default


# def save_crop_with_watermark(frame, box, filename, roi_name=None):
#     x1, y1, x2, y2 = box

#     # ----------- HALF-BODY CROP LOGIC -----------
#     box_height = y2 - y1
#     half_body_y2 = y1 + int(box_height * 0.50)
#     half_body_y2 = min(half_body_y2, frame.shape[0])  # Ensure it doesn't overflow
#     crop = frame[y1:half_body_y2, x1:x2].copy()
    
#     if crop.shape[0] == 0 or crop.shape[1] == 0:
#         print(f"[WARNING] Attempted to save an empty crop for {filename}.")
#         return None

#     # ----------- IMAGE ENHANCEMENT (UPSCALE + SHARPEN) -----------
#     upscale_factor = 3  # 2x enlargement
#     crop = cv2.resize(crop, None, fx=upscale_factor, fy=upscale_factor, interpolation=cv2.INTER_CUBIC)

#     # Sharpen filter
#     sharpen_kernel = np.array([
#         [0, -1, 0],
#         [-1, 5, -1],
#         [0, -1, 0]
#     ])
#     crop = cv2.filter2D(crop, -1, sharpen_kernel)

#     # ----------- ADD WATERMARK -----------
#     font = cv2.FONT_HERSHEY_SIMPLEX
#     scale = 0.6
#     color = (255, 255, 255)
#     thickness = 1
#     margin = 10
    
#     text = os.path.basename(filename)
#     if roi_name:
#         text = f"{text} ({roi_name})"

#     (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
#     x = margin
#     y = crop.shape[0] - margin  # Position text at bottom

#     # Add watermark text
#     overlay = crop.copy()
#     cv2.putText(overlay, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
#     cv2.addWeighted(overlay, 0.8, crop, 0.2, 0, crop)

#     # ----------- SAVE IMAGE -----------
#     os.makedirs(os.path.dirname(filename), exist_ok=True)
#     cv2.imwrite(filename, crop)
#     print(f"[INFO] Saved image: {filename}")
#     return crop



# def stop_all_trackers():
#     """Signal all tracker threads to stop and clear trackers dict."""
#     global trackers, tracker_threads
#     for stream_id, thread in tracker_threads.items():
#         pass
#     trackers.clear()
#     tracker_threads.clear()

# def clear_broadcast_queues(broadcast_queues):
#     """Clear all broadcast queues."""
#     for q in broadcast_queues.values():
#         while not q.empty():
#             try:
#                 q.get_nowait()
#             except queue.Empty:
#                 break

# def run_secondary_yolo_model(frames, model_path="weights/best.pt", conf=0.40,iou=0.5, save_dir="fire_detections"):
#     print("[FIRE YOLO] Running inference...")
#     os.makedirs(save_dir, exist_ok=True)
#     try:
#         fire_model = YOLO(model_path)
#         fire_results = fire_model(frames, conf=conf,iou=iou, verbose=False)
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

# def run_vehicle_model(frames, model_path=vehicle_model, conf=0.20, iou=0.5, save_dir="/mnt/additional-disk/boxmot/src/vehicle_detections", device="cpu"):
#     """Run vehicle-specialized model on a batch of frames and optionally save annotated frames.
#     This is executed only for streams marked vehicle_enabled in stream settings.
#     """
#     if not frames:
#         return []
#     os.makedirs(save_dir, exist_ok=True)
#     plates_dir = os.path.join(save_dir, "plates")
#     os.makedirs(plates_dir, exist_ok=True)
#     frames_dir = os.path.join(save_dir, "frames")
#     os.makedirs(frames_dir, exist_ok=True)
#     try:
#         # Reuse cached model if possible
#         try:
#             vehicle_model = load_model(model_path)
#         except Exception:
#             vehicle_model = YOLO(model_path)
#         results = vehicle_model.track(frames, conf=conf, iou=iou, device="cuda:0", verbose=True, tracker="bytetrack.yaml",half=True)
#         for idx, result in enumerate(results):
#             if result.boxes is None or len(result.boxes) == 0:
#                 continue

#             frame = frames[idx]
#             if frame is None or not isinstance(frame, np.ndarray):
#                 continue

#             # Extract tracking IDs and confidences
#             try:
#                 ids = result.boxes.id.cpu().numpy() if hasattr(result.boxes, 'id') and result.boxes.id is not None else None
#             except Exception:
#                 ids = None

#             try:
#                 confs = result.boxes.conf.cpu().numpy() if hasattr(result.boxes, 'conf') and result.boxes.conf is not None else None
#             except Exception:
#                 confs = None

#             try:
#                 boxes_xyxy = result.boxes.xyxy.cpu().numpy()
#             except Exception:
#                 boxes_xyxy = None

#             if boxes_xyxy is None or confs is None or ids is None:
#                 # Tracking IDs are required to keep one image per ID
#                 continue

#             h, w = frame.shape[:2]
#             pad_ratio = 0.2  # 20% padding around detected plate box
#             for det_i, (xyxy, conf_val, track_id_val) in enumerate(zip(boxes_xyxy[:, :4], confs, ids)):
#                 if track_id_val is None:
#                     continue
#                 tid = int(track_id_val)
#                 conf_f = float(conf_val)

#                 # Keep only highest confidence per track ID
#                 prev = vehicle_best_conf_by_track.get(tid)
#                 if prev is not None and conf_f <= prev['conf']:
#                     continue

#                 x1, y1, x2, y2 = xyxy
#                 bw, bh = (x2 - x1), (y2 - y1)
#                 pad = pad_ratio * max(bw, bh)
#                 # Apply padding and clamp to image bounds
#                 xi1 = int(max(0, min(x1 - pad, w)))
#                 yi1 = int(max(0, min(y1 - pad, h)))
#                 xi2 = int(max(0, min(x2 + pad, w)))
#                 yi2 = int(max(0, min(y2 + pad, h)))
#                 if xi2 <= xi1 or yi2 <= yi1:
#                     continue

#                 plate_crop = frame[yi1:yi2, xi1:xi2]
#                 if plate_crop.size == 0:
#                     continue

#                 # Remove previously saved files for this track to keep only one
#                 prev = vehicle_best_conf_by_track.get(tid)
#                 if prev is not None:
#                     for k in ("plate_path", "frame_path"):
#                         try:
#                             if prev.get(k) and os.path.exists(prev[k]):
#                                 os.remove(prev[k])
#                         except Exception:
#                             pass

#                 # Filenames as date-time only (local IST via gmtime +19800 as used elsewhere)
#                 timestamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime(time.time() + 19800))
#                 plate_path = os.path.join(plates_dir, f"{timestamp}.jpg")

#                 # Ensure plate crops saved as 150x150 thumbnails (plates folder only)
#                 try:
#                     ph, pw = plate_crop.shape[:2]
#                     # Pad to square before resizing to avoid distortion
#                     sq_size = max(ph, pw)
#                     # Handle grayscale vs color
#                     if len(plate_crop.shape) == 2:
#                         square = np.zeros((sq_size, sq_size), dtype=plate_crop.dtype)
#                     else:
#                         square = np.zeros((sq_size, sq_size, plate_crop.shape[2]), dtype=plate_crop.dtype)
#                     y_off = (sq_size - ph) // 2
#                     x_off = (sq_size - pw) // 2
#                     square[y_off:y_off+ph, x_off:x_off+pw] = plate_crop
#                     # Choose interpolation: upscaling -> CUBIC, downscaling -> AREA
#                     interp = cv2.INTER_CUBIC if sq_size < 150 else cv2.INTER_AREA
#                     plate_out = cv2.resize(square, (150, 150), interpolation=interp)
#                 except Exception:
#                     # Fallback to original crop if anything goes wrong
#                     plate_out = plate_crop

#                 cv2.imwrite(plate_path, plate_out)

#                 # Save the full frame image as well
#                 full_frame_path = os.path.join(frames_dir, f"{timestamp}.jpg")
#                 cv2.imwrite(full_frame_path, frame)

#                 # Update best record
#                 vehicle_best_conf_by_track[tid] = {"conf": conf_f, "plate_path": plate_path, "frame_path": full_frame_path}
#         return results
#     except Exception as e:
#         print(f"[VEHICLE_MODEL] Inference error: {e}")
#         return []

# # MODIFIED: load_model to handle various extensions robustly
# def load_model(model_name_or_path):
#     # Check if the model_name_or_path already contains a common extension
#     common_extensions = ['.pt', '.engine', '.onnx', '.tflite','.trt']
#     has_extension = any(model_name_or_path.endswith(ext) for ext in common_extensions)

#     final_path = model_name_or_path
#     if not has_extension:
#         # If no extension, append .pt by default.
#         # This assumes your models without explicit extensions are .pt files.
#         final_path = f"{model_name_or_path}.pt" 

#     if final_path not in model_cache:
#         try:
#             model_cache[final_path] = YOLO(final_path,task="detect")
#             print(f"[INFO] Loaded model: {final_path}")
#         except Exception as e:
#             print(f"[ERROR] Failed to load model {final_path}: {e}")
#             raise # Re-raise to stop execution if a critical model can't be loaded
#     return model_cache[final_path]

# # MODIFIED: Ensure run_inference uses the correct model name/path
# def run_inference(frames, model_name):
#     model = load_model(model_name)
#     batch_size = 10  # Match TRT-supported batch size for consistent throughput
#     results = []
#     start_time = time.time()
#     for i in range(0, len(frames), batch_size):
#         batch = frames[i:i + batch_size]
#         try:
#             # Use FP16 and constrain imgsz to speed up inference
#             batch_results = model(
#                 batch,
#                 conf=0.25,
#                 iou=0.5,
#                 device='cuda:0',
#                 half=True,
#                 verbose=False,
#                 imgsz=640
#             )
#             if hasattr(batch_results, '__iter__') and not isinstance(batch_results, list):
#                 batch_results = list(batch_results)
#             if len(batch_results) != len(batch):
#                 print(f"[WARNING] Mismatch in batch {i//batch_size}: {len(batch)} frames in, {len(batch_results)} results out")
#                 batch_results = batch_results + [None] * (len(batch) - len(batch_results))
#             results.extend(batch_results)
#         except Exception as e:
#             print(f"[ERROR] Error processing batch {i//batch_size}: {str(e)}")
#             results.extend([None] * len(batch))
#     if len(results) != len(frames):
#         print(f"[WARNING] Final results length mismatch: {len(frames)} frames in, {len(results)} results out")
#         results.extend([None] * (len(frames) - len(results)))
#     elapsed = time.time() - start_time
#     return results


# def run_tracking(tracker_type, stream_ids, frames, results, track_data_dict):
#     frame_tracks = {}
#     now = time.time()
#     timing_stats = defaultdict(lambda: {'total_frames': 0, 'total_time': 0.0})

#     for stream_id, frame, result in zip(stream_ids, frames, results):
#         start_time = time.time()
#         frame = np.ascontiguousarray(frame.copy())

#         if stream_id not in trackers:
#             trackers[stream_id] = create_tracker(
#                 tracker_type=tracker_type,
#                 tracker_config=get_tracker_config(tracker_type),
#                 reid_weights="weights/mobilenetv2_x1_4_dukemtmcreid.pt",
#                 device="cuda:0"
#             )

#         tracker = trackers[stream_id]

#         # Build detections safely even if YOLO returned None
#         allowed_classes = [0, 2, 3]  # person, car, motorcycle
#         if (result is None) or (not hasattr(result, 'boxes')) or (result.boxes is None):
#             detections = np.empty((0, 6))
#         else:
#             try:
#                 cls_np = result.boxes.cls.cpu().numpy() if hasattr(result.boxes, 'cls') else None
#                 if cls_np is not None:
#                     result.boxes = result.boxes[np.isin(cls_np, allowed_classes)]
#                 detections = result.boxes.data.cpu().numpy()
#             except Exception:
#                 detections = np.empty((0, 6))

#         if detections.size > 0 and detections.shape[1] == 6:
#             pass
#         elif detections.size > 0 and detections.shape[1] == 5:
#             detections = np.column_stack((detections, np.zeros((detections.shape[0], 1))))
#         elif detections.size == 0:
#             detections = np.empty((0, 6))

#         try:
#             if detections.size > 0:
#                 raw_tracks_output = tracker.update(detections, frame)

#                 if raw_tracks_output is None or (isinstance(raw_tracks_output, np.ndarray) and raw_tracks_output.size == 0):
#                     tracks = np.empty((0, 8))
#                 else:
#                     tracks = np.array(raw_tracks_output)
#                     if tracks.ndim == 1:
#                         if tracks.size == 0:
#                             tracks = np.empty((0, 8))
#                         else:
#                             tracks = tracks[np.newaxis, :]

#                 if tracks.ndim != 2:
#                     tracks = np.empty((0, 8))

#                 if tracks.shape[1] < 6 and tracks.shape[0] > 0:
#                     pad_cols = 6 - tracks.shape[1]
#                     tracks = np.hstack([tracks, np.zeros((tracks.shape[0], pad_cols))])
#                 elif tracks.shape[1] >= 6 and tracks.shape[0] > 0:
#                     tracks = tracks[:, :6]
#                 elif tracks.shape[0] == 0:
#                     tracks = np.empty((0, 6))
#             else:
#                 tracks = np.empty((0, 6))

#             # # --- SAVE VEHICLE CROPS ---
#             # for det in detections:
#             #     x1, y1, x2, y2, conf, cls = det
#             #     cls = int(cls)
#             #     if cls in [2, 3]:  # Car or motorcycle
#             #         margin = 20
#             #         x1 = max(int(x1) - margin, 0)
#             #         y1 = max(int(y1) - margin, 0)
#             #         x2 = min(int(x2) + margin, frame.shape[1])
#             #         y2 = min(int(y2) + margin, frame.shape[0])

#             #         crop = frame[y1:y2, x1:x2]
#             #         if crop.size > 0:
#             #             ts = int(time.time() * 1000)
#             #             save_path = VEHICLE_SAVE_DIR / f"{stream_id}_{cls}_{ts}.jpg"
#             #             cv2.imwrite(str(save_path), crop)

#         except Exception as e:
#             print(f"[{stream_id}] Tracker update failed: {e}")
#             tracks = np.empty((0, 6))

#         frame_tracks[stream_id] = (frame, tracks, now)
#         track_time = time.time() - start_time
#         timing_stats[stream_id]['total_frames'] += 1
#         timing_stats[stream_id]['total_time'] += track_time

#         if timing_stats[stream_id]['total_frames'] % 100 == 0:
#             avg_track_time = timing_stats[stream_id]['total_time'] / timing_stats[stream_id]['total_frames']
#             print(f"[{stream_id}] Avg tracking time: {avg_track_time:.4f}s")

#     return frame_tracks
# # MODIFIED: render_and_send for capture cooldown and webhook args
# def render_and_send(frame_tracks, track_data_dict, broadcast_queues):
#     global frame_times, face_model, CAPTURE_COOLDOWN_SECONDS
#     timing_stats = defaultdict(lambda: {'total_frames': 0, 'total_time': 0.0})
#     render_start_time = time.time()
    
#     for stream_id, (frame, tracks, now) in frame_tracks.items():
#         stream_start_time = time.time()
#         person_count = len(tracks)
#         track_data = track_data_dict.setdefault(stream_id, {})
#         frame = np.ascontiguousarray(frame)
        
#         # Track processing timing
#         track_processing_start = time.time()
#         for track in tracks:
#             x1, y1, x2, y2 = map(int, track[:4])
#             track_id = int(track[4])
#             conf = float(track[5])
#             duration = now - track_data.get(track_id, {}).get('start_time', now)

#             track_data.setdefault(track_id, {
#                 'start_time': now,
#                 'last_seen': now,
#                 'images': [],
#                 'conf_history': [],
#                 'best_conf': 0.0,
#                 'last_capture_time': 0.0
#             })

#             cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
#             roi_name = is_any_roi(stream_id, (cx, cy))

#             if roi_name is not None and (now - track_data[track_id]['last_capture_time'] >= CAPTURE_COOLDOWN_SECONDS):
#                 person_crop = frame[y1:y2, x1:x2]

#                 # Run face detection on the crop
#                 results = face_model(person_crop, conf=0.25,iou=0.15,verbose=False,half=True)
#                 faces = results[0].boxes if hasattr(results[0], 'boxes') else []
#                 if faces is None or len(faces) == 0:
#                     continue  # No face detected, skip saving

#                 # Create separate folder for each stream_id/cam
#                 stream_folder = f"captures/stream_{stream_id}"
#                 os.makedirs(stream_folder, exist_ok=True)
#                 filename_timestamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime(now + 19800))
#                 duration_seconds = int(duration)
#                 img_path = f"{stream_folder}/{filename_timestamp}-{track_id}-{roi_name}-{duration_seconds}s.jpg"
#                 crop_with_watermark_result = save_crop_with_watermark(frame, (x1, y1, x2, y2), img_path, roi_name=roi_name)
#                 if crop_with_watermark_result is None:
#                     continue

#                 data = track_data[track_id]
#                 data['images'].append(img_path)
#                 data['conf_history'].append(conf)
#                 data['best_conf'] = conf
#                 data['last_capture_time'] = now

#                 if conf >= 0.70:
#                     threading.Thread(target=send_webhook,
#                                     args=(track_id, conf, int(duration), data['images'], roi_name, x1, y1, x2, y2),
#                                     daemon=True).start()
#                 # -------- ------- store in database ---------------
                
#                 timestamp_str = time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(now + 19800))
#                 store_capture_data(
#                     stream_id=stream_id,
#                     track_id=track_id,
#                     roi_name=roi_name,
#                     confidence=conf,
#                     duration=duration_seconds,
#                     image_path=img_path,
#                     timestamp=timestamp_str,
#                     x1=x1,
#                     y1=y1,
#                     x2=x2,
#                     y2=y2
#                 )


#             # ----------------- end of store in database -----------------
                
#             track_data[track_id]['last_seen'] = now
#             color = (0, 255, 0) if conf > 0.7 else (255, 0, 0)
#             cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)  # Thinner rectangle
#             label = f"ID:{track_id}"  # Simplified label
#             cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

#         track_processing_time = time.time() - track_processing_start
        
#         # FPS calculation timing
#         fps_calc_start = time.time()
#         frame_times[stream_id].append(time.time())
#         stream_fps = 0
#         if len(frame_times[stream_id]) > 1:
#             diffs = np.diff(frame_times[stream_id])
#             if len(diffs) > 0 and np.mean(diffs) > 0:
#                 stream_fps = 1 / np.mean(diffs)
#         fps_calc_time = time.time() - fps_calc_start

#         # Encoding timing (downscale for UI + lower quality)
#         encode_start = time.time()
#         try:
#             display = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
#         except Exception:
#             display = frame
#         _, jpeg = cv2.imencode('.jpg', display, [int(cv2.IMWRITE_JPEG_QUALITY), 40])
#         encode_time = time.time() - encode_start

#         # Message creation timing
#         msg_create_start = time.time()
#         msg = json.dumps({
#             "stream_id": stream_id,
#             "image": base64.b64encode(jpeg).decode(),
#             "fps": round(stream_fps, 1),
#             "person_count": person_count
#         })
#         msg_create_time = time.time() - msg_create_start
#         # Queue operations timing
#         queue_start = time.time()
#         q = broadcast_queues.get("default")
#         if q:
#             try:
#                 # Preserve UI frames: block briefly instead of dropping
#                 q.put(msg, timeout=0.5)
#             except queue.Full:
#                 print(f"[RENDER_DEBUG] [{stream_id}] UI queue full; timed out waiting to enqueue. Dropping to avoid deadlock.")
#         else:
#             print(f"[RENDER_DEBUG] [{stream_id}] No broadcast queue found!")
#         queue_time = time.time() - queue_start

#         stream_total_time = time.time() - stream_start_time
#         timing_stats[stream_id]['total_frames'] += 1
#         timing_stats[stream_id]['total_time'] += stream_total_time
        
        
#         # Only log every 50 frames to reduce noise
#         if timing_stats[stream_id]['total_frames'] % 50 == 0:
#             if timing_stats[stream_id]['total_frames'] % 100 == 0:
#                 avg_render_time = timing_stats[stream_id]['total_time'] / timing_stats[stream_id]['total_frames']
    
#     total_render_time = time.time() - render_start_time
        
                
#     # --- ROI Polygon Utilities (from previous updates, included for completeness) ---
# def point_in_polygon(point, polygon):
#     x, y = point
#     inside = False
#     n = len(polygon)
#     if n < 3:
#         return False
#     px1, py1 = polygon[0]
#     for i in range(n + 1):
#         px2, py2 = polygon[i % n]
#         if y > min(py1, py2):
#             if y <= max(py1, py2):
#                 if x <= max(px1, px2):
#                     if py1 != py2:
#                         xinters = (y - py1) * (px2 - px1) / (py2 - py1 + 1e-9) + px1
#                     else:
#                         xinters = px1
#                     if px1 == px2 or x <= xinters:
#                         inside = not inside
#         px1, py1 = px2, py2
#     return inside

# def is_any_roi(stream_id, point):
#     rois_for_stream = stream_rois.get(stream_id, [])
#     for roi_info in rois_for_stream:
#         if "name" in roi_info and "polygon" in roi_info:
#             if point_in_polygon(point, roi_info["polygon"]):
#                 return roi_info["name"]
#         else:
#             print(f"[WARNING] Malformed ROI info found for stream {stream_id}: {roi_info}")
#     return None

# def scale_roi_polygon(polygon_coords, width, height):
#     if polygon_coords and all(0 <= val <= 1 for val in polygon_coords[0]):
#         return [[int(x * width), int(y * height)] for x, y in polygon_coords]
#     return polygon_coords

# def read_rois_json(filepath):
#     global stream_rois
#     print(f"[INFO] Attempting to read ROI file from {filepath}")
#     try:
#         with open(filepath, 'r') as f:
#             rois_raw = json.load(f)
        
#         scaled_rois_temp = {}
#         for stream_id, zones_data in rois_raw.items():
#             scaled_polys_for_stream = []
#             for zone_name, polygon_coords in zones_data.items():
#                 scaled = scale_roi_polygon(polygon_coords, FRAME_W, FRAME_H)
                
#                 for x, y in scaled:
#                     if not (0 <= x < FRAME_W and 0 <= y < FRAME_H):
#                         print(f"[WARNING] ROI point ({x},{y}) for stream {stream_id} zone {zone_name} is outside frame size {FRAME_W}x{FRAME_H}")
                
#                 scaled_polys_for_stream.append({"name": zone_name, "polygon": scaled})
#             scaled_rois_temp[stream_id] = scaled_polys_for_stream
        
#         stream_rois = scaled_rois_temp
#         print(f"[INFO] Successfully loaded and scaled ROIs from {filepath}")
#     except FileNotFoundError:
#         print(f"[WARNING] ROI file not found at {filepath}. No ROIs loaded.")
#         stream_rois = {}
#     except json.JSONDecodeError as e:
#         print(f"[ERROR] read_rois_json: Failed to parse JSON from {filepath}: {e}")
#         stream_rois = {}
#     except Exception as e:
#         print(f"[ERROR] read_rois_json: An unexpected error occurred while loading ROIs from {filepath}: {e}")

# def run_yolo_batch(broadcast_queues):
#     model_name = get_setting("model", "yolov8n.pt")
#     tracker_type = get_setting("tracker", "deepocsort")
#     track_data_dict = {}
#     last_debug_time = time.time()
#     pipeline_stats = {'total_cycles': 0, 'total_frames_processed': 0, 'total_pipeline_time': 0.0}

#     print(f"[YOLO] Initializing with model: {model_name}, tracker: {tracker_type}")
#     try:
#         _ = load_model(model_name)
#     except Exception as e:
#         print(f"[CRITICAL] Failed to load detection model '{model_name}': {e}")
#         return

#     read_rois_json(filepath)

#     while True:
#         try:
#             pipeline_start_time = time.time()
            
#             # Debug logging every 10 seconds
#             current_time = time.time()
#             if current_time - last_debug_time > 10.0:
#                 if pipeline_stats['total_cycles'] > 0:
#                     avg_pipeline_time = pipeline_stats['total_pipeline_time'] / pipeline_stats['total_cycles']
#                     avg_frames_per_cycle = pipeline_stats['total_frames_processed'] / pipeline_stats['total_cycles']
#                 last_debug_time = current_time

#             # Batch collection timing
#             batch_start_time = time.time()
#             batch = get_dynamic_batch(global_frame_queue, max_batch_size=10, timeout=0.05)  # Reduced timeout
#             batch_collection_time = time.time() - batch_start_time
            
#             if not batch:
#                 time.sleep(0.01)  # Reduced sleep from 0.05s
#                 continue

#             # Frame preparation timing
#             frame_prep_start = time.time()
#             stream_ids = []
#             frames = []

#             for i, item in enumerate(batch):
#                 if not isinstance(item, (tuple, list)) or len(item) != 3:
#                     print(f"[YOLO_BATCH] Skipping invalid batch item at index {i}: {item}")
#                     continue
#                 stream_id, timestamp, frame_data = item

#                 if isinstance(frame_data, bytes):
#                     if len(frame_data) < 100:
#                         continue
#                     frame = np.frombuffer(frame_data, np.uint8).reshape((FRAME_H, FRAME_W, 3))
#                 elif isinstance(frame_data, np.ndarray):
#                     frame = frame_data
#                 else:
#                     continue

#                 if not hasattr(frame, 'shape'):
#                     continue

#                 # --- Optional preprocessing (disabled by default) ---
#                 if ENABLE_PREPROC:
#                     try:
#                         hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
#                         h, s, v = cv2.split(hsv)
#                         clahe_v = CLAHE.apply(v)
#                         preprocessed_hsv = cv2.merge([h, s, clahe_v])
#                         preprocessed_frame = cv2.cvtColor(preprocessed_hsv, cv2.COLOR_HSV2BGR)
#                         preprocessed_frame = cv2.LUT(preprocessed_frame, LOOK_UP)
#                         frame = preprocessed_frame
#                     except Exception:
#                         pass

#                 stream_ids.append(stream_id)
#                 frames.append(frame)

#             if not frames:
#                 print(f"[YOLO_BATCH_DEBUG] No valid frames after preparation")
#                 continue

#             if len(stream_ids) != len(frames):
#                 min_length = min(len(stream_ids), len(frames))
#                 stream_ids = stream_ids[:min_length]
#                 frames = frames[:min_length]

#             frame_prep_time = time.time() - frame_prep_start
          
#             # YOLO inference timing
#             inference_start_time = time.time()
#             yolo_results = run_inference(frames, model_name)
#             inference_time = time.time() - inference_start_time

#             # Vehicle model: run only for streams marked as vehicle_enabled
#             try:
#                 # Throttle vehicle model to reduce load
#                 run_yolo_batch._cycle = getattr(run_yolo_batch, '_cycle', 0) + 1
#                 enabled_indices = [idx for idx, sid in enumerate(stream_ids) if is_vehicle_enabled(sid)]
#                 if enabled_indices and (run_yolo_batch._cycle % 10 == 0):
#                     veh_frames = [frames[idx] for idx in enabled_indices]
#                     # Downscale frames for vehicle model to cut compute
#                     try:
#                         veh_frames = [cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for f in veh_frames]
#                     except Exception:
#                         pass
#                     _ = run_vehicle_model(veh_frames)
#             except Exception as e:
#                 print(f"[YOLO_BATCH] Vehicle model step error: {e}")

#             # Tracking timing
#             tracking_start_time = time.time()
#             frame_tracks = run_tracking(tracker_type, stream_ids, frames, yolo_results, track_data_dict)
#             tracking_time = time.time() - tracking_start_time

#             # Rendering timing
#             rendering_start_time = time.time()
#             for sid, frm, trk in zip(stream_ids, frames, frame_tracks):
#                 render_and_send(sid, frm, trk, broadcast_queues)
#             rendering_time = time.time() - rendering_start_time

#             # Pipeline statistics
#             total_pipeline_time = time.time() - pipeline_start_time
#             pipeline_stats['total_cycles'] += 1
#             pipeline_stats['total_frames_processed'] += len(frames)
#             pipeline_stats['total_pipeline_time'] += total_pipeline_time

          
#             # Calculate pipeline FPS
#             pipeline_fps = len(frames) / total_pipeline_time if total_pipeline_time > 0 else 0

#         except Exception as e:
#             print(f"[YOLO_BATCH] Critical error in batch processing loop: {e}")
#             continue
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


face_model = YOLO("yolov8n-face-lindevs.pt") # Load your face detection model
vehicle_model = YOLO("/mnt/additional-disk/boxmot/weights/license-plate-finetune-v1m.pt")
from concurrent.futures import ThreadPoolExecutor

# Thread pool for saving images
_vehicle_save_pool = ThreadPoolExecutor(max_workers=4)
# --- Global Variables ---
SETTINGS_FILE = Path("/mnt/additional-disk/boxmot/stream_settings.json")
MODEL_AND_TRACKER_SELECTION=Path("/mnt/additional-disk/boxmot/model_and_tracker_selection.json")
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
        except Exception:
            print(f"[ERROR] Failed to read setting from {MODEL_AND_TRACKER_SELECTION}: {e}")
            return default
    return default

# --- MODIFIED: save_crop_with_watermark to correctly use a crop and re-enable face check ---
def save_crop_with_watermark(frame, box, filename, roi_name=None):
    print("save_crop_with_watermark")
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
    print(f"[INFO] Saved image: {filename}")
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

def run_secondary_yolo_model(frames, model_path="weights/best.pt", conf=0.40,iou=0.5, save_dir="fire_detections"):
    print("[FIRE YOLO] Running inference...")
    os.makedirs(save_dir, exist_ok=True)
    try:
        fire_model = YOLO(model_path)
        fire_results = fire_model(frames, conf=conf,iou=iou, verbose=False)
        for idx, result in enumerate(fire_results):
            if result.boxes is not None and len(result.boxes) > 0:
                annotated_frame = result.plot()
                timestamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime(time.time() + 19800))
                filename = os.path.join(save_dir, f"fire_{timestamp}_{idx}.jpg")
                cv2.imwrite(filename, annotated_frame)
                print(f"[FIRE YOLO] Saved detection frame: {filename}")
            else:
                print(f"[FIRE YOLO] No detection in frame {idx}")
        return fire_results
    except Exception as e:
        print(f"[FIRE YOLO] Inference error: {e}")
        return []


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

def _save_vehicle_images(plate_path, plate_out, frame_path, frame):
    try:
        cv2.imwrite(plate_path, plate_out)
        cv2.imwrite(frame_path, frame)
    except Exception as e:
        print(f"[VEHICLE_MODEL] Error saving images: {e}")


def run_vehicle_model(
    frames,
    model_path=vehicle_model,
    conf=0.20,
    iou=0.5,
    save_dir="/mnt/additional-disk/boxmot/src/vehicle_detections",
    device="cuda:0"
):
    """Run vehicle-specialized model on a batch of frames and optionally save annotated frames.
    This is executed only for streams marked vehicle_enabled in stream settings.
    """
    if not frames:
        return []
    print("[VEHICLE_MODEL] Running inference...")
    os.makedirs(save_dir, exist_ok=True)
    plates_dir = os.path.join(save_dir, "plates")
    frames_dir = os.path.join(save_dir, "frames")
    os.makedirs(plates_dir, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)

    try:
        # Cache / load model
        try:
            v_model = load_model(model_path)
        except Exception:
            v_model = YOLO(model_path)

        results = v_model.track(
            frames,
            conf=conf,
            iou=iou,
            device=device,
            verbose=False,
            tracker="bytetrack.yaml",
            half=True,
        )

        for idx, result in enumerate(results):
            if result.boxes is None or len(result.boxes) == 0:
                continue
            frame = frames[idx]
            if frame is None or not isinstance(frame, np.ndarray):
                continue

            # Extract info
            try:
                ids = result.boxes.id.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            except Exception:
                continue

            h, w = frame.shape[:2]
            pad_ratio = 0.2

            for xyxy, conf_val, track_id_val in zip(boxes_xyxy, confs, ids):
                if track_id_val is None:
                    print("[VEHICLE_MODEL] Track ID is None")
                    continue
                tid = int(track_id_val)
                conf_f = float(conf_val)

                # Keep only highest confidence
                prev = vehicle_best_conf_by_track.get(tid)
                if prev and conf_f <= prev["conf"]:
                    continue

                x1, y1, x2, y2 = xyxy
                bw, bh = (x2 - x1), (y2 - y1)
                pad = pad_ratio * max(bw, bh)

                xi1 = int(max(0, x1 - pad))
                yi1 = int(max(0, y1 - pad))
                xi2 = int(min(w, x2 + pad))
                yi2 = int(min(h, y2 + pad))

                if xi2 <= xi1 or yi2 <= yi1:
                    continue

                plate_crop = frame[yi1:yi2, xi1:xi2]
                if plate_crop.size == 0:
                    continue

                # Delete previous files for this track
                if prev:
                    for k in ("plate_path", "frame_path"):
                        try:
                            if prev.get(k) and os.path.exists(prev[k]):
                                os.remove(prev[k])
                        except Exception:
                            pass

                # Save timestamp
                timestamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(time.time() + 19800))
                plate_path = os.path.join(plates_dir, f"{timestamp}.jpg")
                full_frame_path = os.path.join(frames_dir, f"{timestamp}.jpg")

                # Only downscale (skip upscaling to 150x150)
                try:
                    ph, pw = plate_crop.shape[:2]
                    if ph > 150 or pw > 150:
                        interp = cv2.INTER_AREA
                        plate_out = cv2.resize(plate_crop, (150, 150), interpolation=interp)
                    else:
                        plate_out = plate_crop
                except Exception:
                    plate_out = plate_crop

                # Offload saving to thread pool
                _vehicle_save_pool.submit(
                    _save_vehicle_images,
                    plate_path,
                    plate_out,
                    full_frame_path,
                    frame.copy(),
                )

                # Update best record
                vehicle_best_conf_by_track[tid] = {
                    "conf": conf_f,
                    "plate_path": plate_path,
                    "frame_path": full_frame_path,
                }

        return results

    except Exception as e:
        print(f"[VEHICLE_MODEL] Inference error: {e}")
        return []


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
    
    # Process frames in smaller batches to avoid memory issues
    batch_size = 10  # Reduced batch size
    results = []
    
    for i in range(0, len(frames), batch_size):
        batch = frames[i:i + batch_size]
        try:
            # Run inference on the current batch
            batch_results = model(batch, conf=0.25, iou=0.5, device='cuda:0', half=True, verbose=False)
            
            # If batch_results is a generator, convert to list
            if hasattr(batch_results, '__iter__') and not isinstance(batch_results, list):
                batch_results = list(batch_results)
                
            # Ensure we got results for all frames in this batch
            if len(batch_results) != len(batch):
                print(f"[WARNING] Mismatch in batch {i//batch_size}: {len(batch)} frames in, {len(batch_results)} results out")
                # Pad with None for failed frames to maintain alignment
                batch_results = batch_results + [None] * (len(batch) - len(batch_results))
                
            results.extend(batch_results)
            
        except Exception as e:
            print(f"[ERROR] Error processing batch {i//batch_size}: {str(e)}")
            # If we encounter an error, add None for each frame in the failed batch
            results.extend([None] * len(batch))
    
    # Final check to ensure we have results for all frames
    if len(results) != len(frames):
        print(f"[WARNING] Final results length mismatch: {len(frames)} frames in, {len(results)} results out")
        # Pad with None if needed to match input length
        results.extend([None] * (len(frames) - len(results)))
    
    return results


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
                    # print(f"[{stream_id}] Tracker returned empty/None, set tracks to {tracks.shape}")
                else:
                    tracks = np.array(raw_tracks_output)

                    if tracks.ndim == 1:
                        # This means it returned a single track as 1D array, or an empty (0,)
                        # If it's truly empty like (0,), ensure it becomes (0, N)
                        if tracks.size == 0:
                            # A common output for no tracks might be an empty list or np.array(0,)
                            # If so, force it to be a 2D array with 0 rows
                            tracks = np.empty((0, 8)) # Assuming 8 columns for Boxmot output
                            # print(f"[{stream_id}] 1D empty tracks (size 0) converted to {tracks.shape}")
                        else:
                            # It's a single track returned as 1D array, needs to be 2D
                            tracks = tracks[np.newaxis, :]
                            # print(f"[{stream_id}] 1D non-empty track converted to {tracks.shape}")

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
def render_and_send(frame_tracks, track_data_dict, broadcast_queues):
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
                 if conf >= 0.70:
                     threading.Thread(target=send_webhook,
                                     args=(track_id, conf, int(duration), data['images'], roi_name, x1, y1, x2, y2),
                                     daemon=True).start()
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
       
       
         # Only log every 50 frames to reduce noise
         if timing_stats[stream_id]['total_frames'] % 50 == 0:
             if timing_stats[stream_id]['total_frames'] % 100 == 0:
                 avg_render_time = timing_stats[stream_id]['total_time'] / timing_stats[stream_id]['total_frames']
   
     total_render_time = time.time() - render_start_time
#   ROI Polygon Utilities (from previous updates, included for completeness) ---
def point_in_polygon(point, polygon):
    x, y = point
    inside = False
    n = len(polygon)
    if n < 3:
        # print(f"[PIP-DEBUG] Polygon too few points: {polygon}")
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
    # print(f"[PIP-DEBUG] point={point}, polygon={polygon}, inside={inside}")
    return inside

def is_any_roi(stream_id, point):
    rois_for_stream = stream_rois.get(stream_id, [])
    # print(f"[ROI-DEBUG] stream_id={stream_id}, point={point}, rois_for_stream={rois_for_stream}")
    for roi_info in rois_for_stream:
        if "name" in roi_info and "polygon" in roi_info:
            # print(f"[ROI-DEBUG] Checking ROI: name={roi_info['name']}, polygon={roi_info['polygon']}")
            if point_in_polygon(point, roi_info["polygon"]):
                # print(f"[ROI-DEBUG] Point {point} is inside ROI {roi_info['name']}")
                return roi_info["name"]
            else:
                pass
                # print(f"[ROI-DEBUG] Point {point} is NOT inside ROI {roi_info['name']}")
        else:
            print(f"[WARNING] Malformed ROI info found for stream {stream_id}: {roi_info}")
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
            scaled_polys_for_stream = []
            for zone_name, polygon_coords in zones_data.items():
                scaled = scale_roi_polygon(polygon_coords, FRAME_W, FRAME_H)
                
                for x, y in scaled:
                    if not (0 <= x < FRAME_W and 0 <= y < FRAME_H):
                        print(f"[WARNING] ROI point ({x},{y}) for stream {stream_id} zone {zone_name} is outside frame size {FRAME_W}x{FRAME_H}")
                
                scaled_polys_for_stream.append({"name": zone_name, "polygon": scaled})
            scaled_rois_temp[stream_id] = scaled_polys_for_stream
        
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

def run_yolo_batch(broadcast_queues):
    model_name = get_setting("model", "yolov8n.pt")  # Default model
    tracker_type = get_setting("tracker", "deepocsort")
    track_data_dict = {}

    print(f"[YOLO] Initializing with model: {model_name}, tracker: {tracker_type}")

    # Load YOLO model once at startup
    try:
        _ = load_model(model_name)
    except Exception as e:
        print(f"[CRITICAL] Failed to load detection model '{model_name}': {e}")
        return

    read_rois_json(filepath)  # Load ROIs once

    while True:
        try:
            # Fetch dynamic batch
            batch = get_dynamic_batch(global_frame_queue, max_batch_size=16, timeout=2)
            if not batch:
                print("[YOLO_BATCH] No frames in batch")
                time.sleep(0.1)
                continue
            stream_ids = []
            frames = []

            for i, item in enumerate(batch):
                try:
                    if not isinstance(item, (tuple, list)) or len(item) not in (2, 3):
                        print(f"[YOLO_BATCH] Skipping invalid batch item at index {i}: {item}")
                        continue

                    # --- Case 1: (stream_id, frame) ---
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        stream_id, frame = item
                        if isinstance(stream_id, str) and hasattr(frame, 'shape'):
                            stream_ids.append(stream_id)
                            frames.append(frame)
                            continue

                    # --- Case 2: (stream_id, timestamp, frame_data) ---
                    elif isinstance(item, (list, tuple)) and len(item) == 3:
                        stream_id, timestamp, frame_data = item

                        if isinstance(frame_data, bytes):
                            try:
                                if len(frame_data) < 100:
                                    print(f"[YOLO_BATCH] Frame too small to decode for {stream_id} (size: {len(frame_data)})")
                                    continue
                                np_arr = np.frombuffer(frame_data, np.uint8)
                                expected_size = FRAME_W * FRAME_H * 3
                                if len(np_arr) != expected_size:
                                    print(f"[YOLO_BATCH] Incorrect frame size from {stream_id}. Got {len(np_arr)} bytes.")
                                    continue
                                frame = np_arr.reshape((FRAME_H, FRAME_W, 3))
                                if frame is None:
                                    print(f"[YOLO_BATCH] Failed to decode frame for {stream_id}")
                                    continue
                            except Exception as e:
                                print(f"[YOLO_BATCH] Error decoding frame for {stream_id}: {e}")
                                continue

                        elif isinstance(frame_data, np.ndarray):
                            frame = frame_data
                        else:
                            print(f"[YOLO_BATCH] Unsupported frame type for {stream_id}: {type(frame_data)}")
                            continue

                        if not hasattr(frame, 'shape'):
                            print(f"[YOLO_BATCH] Frame for {stream_id} has no shape attribute")
                            continue

                        # --- Optional preprocessing (disabled by default) ---
                        if ENABLE_PREPROC:
                            try:
                                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                                h, s, v = cv2.split(hsv)
                                clahe_v = CLAHE.apply(v)
                                preprocessed_hsv = cv2.merge([h, s, clahe_v])
                                preprocessed_frame = cv2.cvtColor(preprocessed_hsv, cv2.COLOR_HSV2BGR)
                                preprocessed_frame = cv2.LUT(preprocessed_frame, LOOK_UP)
                                frame = preprocessed_frame
                            except Exception:
                                pass

                        stream_ids.append(stream_id)
                        frames.append(frame)
                        continue

                    # --- Unknown format ---
                    print(f"[YOLO_BATCH] Warning: Unexpected item format at index {i}: {type(item)}")
                    if hasattr(item, '__len__'):
                        print(f"[YOLO_BATCH] Item length: {len(item)}")
                        for j, subitem in enumerate(item):
                            print(f"[YOLO_BATCH]   Subitem {j} type: {type(subitem)}")

                        # Special case: Handle (stream_id, timestamp) without frame data
                        if len(item) == 2 and isinstance(item[0], str) and isinstance(item[1], float):
                            print(f"[YOLO_BATCH] Warning: Detected (stream_id, timestamp) without frame data. Skipping.")
                            continue

                except Exception as e:
                    print(f"[YOLO_BATCH] Error processing item {i}: {e}")

            if not frames:
                print("[YOLO_BATCH] No valid frames found in batch")
                continue

            # Ensure stream_ids and frames have the same length
            if len(stream_ids) != len(frames):
                print(f"[YOLO_BATCH] Mismatch between stream_ids ({len(stream_ids)}) and frames ({len(frames)}) count. Resyncing...")
                min_length = min(len(stream_ids), len(frames))
                if min_length == 0:
                    print("[YOLO_BATCH] No valid frames to process after resync")
                    continue
                stream_ids = stream_ids[:min_length]
                frames = frames[:min_length]

            try:
                # Run YOLO detection
                yolo_results = run_inference(frames, model_name)

                # --- VEHICLE DEDUCTION HOOK ---
                # --- VEHICLE DEDUCTION HOOK ---
                veh_frames = []
                veh_stream_ids = []
                vehicle_classes = {2, 3, 5, 7}  # car, motorcycle, bus, truck

                for idx, result in enumerate(yolo_results):
                    if result is None or not hasattr(result, "boxes") or result.boxes is None:
                        continue

                    classes = result.boxes.cls.cpu().numpy().astype(int)

                    if any(c in vehicle_classes for c in classes):
                        sid = stream_ids[idx]
                        veh_stream_ids.append(sid)
                        veh_frames.append(frames[idx].copy())  # ✅ safe copy

                if veh_frames:
                    def vehicle_job(frames_copy, ids_copy):
                        try:
                            for f, sid in zip(frames_copy, ids_copy):
                                run_vehicle_model(f, sid)   # ✅ one frame at a time
                        except Exception as e:
                            print(f"[YOLO_BATCH] Vehicle model step error: {e}")

                    threading.Thread(
                        target=vehicle_job,
                        args=(veh_frames, veh_stream_ids),
                        daemon=True
                    ).start()
                # --- END VEHICLE HOOK ---

                # Run tracking
                frame_tracks = run_tracking(tracker_type, stream_ids, frames, yolo_results, track_data_dict)

                # Render + send to UI / database
                render_and_send(frame_tracks, track_data_dict, broadcast_queues)

            except Exception as e:
                print(f"[YOLO_BATCH] Error during processing: {e}")
                import traceback
                traceback.print_exc()

        except Exception as e:
            print(f"[YOLO_BATCH] Critical error in batch processing loop: {e}")
            continue
