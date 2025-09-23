import os, time, threading, base64, json, cv2
from ultralytics import YOLO
from boxmot.tracker_zoo import create_tracker, get_tracker_config
from collecter import frame_queues
from webhook import send_webhook
import queue
from collections import defaultdict
import numpy as np
from face_crap import save_crop_with_face_check
import json
from collecter import global_frame_queue
from roi_zone import is_any_roi , read_rois_json


import json
from pathlib import Path

SETTINGS_FILE = Path("/home/quadro/boxmot/stream_settings.json")
MODEL_AND_TRACKER_SELECTION=Path("/home/quadro/boxmot/model_and_tracker_selection.json")
def get_setting(key, default=None):
    if MODEL_AND_TRACKER_SELECTION.exists():
        try:
            data = json.loads(MODEL_AND_TRACKER_SELECTION.read_text())
            return data.get(key, default)
        except Exception:
            return default
    return default

trackers_lock = threading.Lock()
trackers = {}
tracker_threads = {}
stream_rois = {}
filepath="/home/quadro/boxmot/rois.json"

broadcast_queues = {"default": queue.Queue(maxsize=100)}


frame_times = defaultdict(list)

def save_crop_with_watermark(frame, box, filename):
    crop = save_crop_with_face_check(frame, box)
    if crop is None:
        return None
    # Add watermark (filename) to the crop
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    color = (255, 255, 255)
    thickness = 2
    margin = 8
    text = os.path.basename(filename)
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = margin
    y = crop.shape[0] - margin
    overlay = crop.copy()
    cv2.putText(overlay, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.8, crop, 0.2, 0, crop)
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    cv2.imwrite(filename, crop)
    return crop




def stop_all_trackers():
    """Signal all tracker threads to stop and clear trackers dict."""
    global trackers, tracker_threads
    for stream_id, thread in tracker_threads.items():
        # No built-in way to stop threads, so use a shared stop flag (not implemented yet)
        # For now, just clear trackers and rely on queue starvation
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

def run_secondary_yolo_model(frames, model_path="weights/best.pt", conf=0.25,iou=0.5, save_dir="fire_detections"):
    print("[FIRE YOLO] Running inference...")
    
    os.makedirs(save_dir, exist_ok=True)
    
    try:
        fire_model = YOLO(model_path)
        fire_results = fire_model(frames, conf=conf,iou=iou, verbose=False)
        
        for idx, result in enumerate(fire_results):
            if result.boxes is not None and len(result.boxes) > 0:
                # Annotate the frame
                annotated_frame = result.plot()
                
                # Generate filename with timestamp
                timestamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime(time.time() + 19800))
                filename = os.path.join(save_dir, f"fire_{timestamp}_{idx}.jpg")
                
                # Save the frame
                cv2.imwrite(filename, annotated_frame)
                print(f"[FIRE YOLO] Saved detection frame: {filename}")
            else:
                print(f"[FIRE YOLO] No detection in frame {idx}")
        
        return fire_results
        
    except Exception as e:
        print(f"[FIRE YOLO] Inference error: {e}")
        return []



def run_yolo_batch(broadcast_queues):
    """
    Single global batch inference worker.
    Consumes batches from global_frame_queue, each batch is [(stream_id, frame), ...].
    """
    read_rois_json(filepath)
    global tracker_threads
    tracker_threads['global'] = threading.current_thread()
    smoothed_fps = {}
    track_data_dict = {}
    prev_time = time.time()
    # Read selected model/tracker from settings
    model_name = get_setting("model", "yolov8n")
    tracker_type = get_setting("tracker", "deepocsort")
    print(f"[DEBUG] Using model on yolo: {model_name}, tracker: {tracker_type}")
    model = YOLO(f"{model_name}.pt")
    trackers_local = trackers
    while True:
        try:
            batch = global_frame_queue.get(timeout=2)  # batch: [(stream_id, frame), ...]
        except queue.Empty:
            continue
        if not batch:
            continue
        frames = [frame for (_, frame) in batch]
        stream_ids = [stream_id for (stream_id, _) in batch]
        # print(f"[DEBUG] Inference batch: {len(frames)} frames, frame type: {type(frames[0]) if frames else 'None'}")
        try:
            fire_results = run_secondary_yolo_model(frames)
            results = model(frames, conf=0.3, half=True, iou=0.5, device='cuda:0' if torch.cuda.is_available() else 'cpu', verbose=False)
            # print(f"[DEBUG] YOLO results: {results}")
        except Exception as e:
            print(f"[YOLO] Inference error: {e}")
            continue
        if not results:
            print("[DEBUG] YOLO returned empty results!")
            
        for stream_id, frame, result in zip(stream_ids, frames, results):
            frame = frame.copy()
            if stream_id not in trackers_local:
                trackers_local[stream_id] = create_tracker(
                    tracker_type=tracker_type,
                    tracker_config=get_tracker_config(tracker_type),
                    reid_weights="weights/mobilenetv2_x1_4_dukemtmcreid.pt",
                    device="cuda:0"
                )
            tracker = trackers_local[stream_id]
            person_mask = result.boxes.cls == 0
            result.boxes = result.boxes[person_mask]
            detections = result.boxes.data.cpu().numpy()
            track_data = track_data_dict.setdefault(stream_id, {})
            try:
                tracks = tracker.update(detections, frame)
            except Exception as e:
                print(f"[{stream_id}] Tracker update failed: {e}")
                continue
            now = time.time()
            person_count = len(tracks)
            for track in tracks:
                x1, y1, x2, y2 = map(int, track[:4])
                track_id = int(track[4])
                conf = float(track[5])
                duration = now - track_data.get(track_id, {}).get('start_time', now)
                track_data.setdefault(track_id, {
                    'start_time': now, 'last_seen': now, 'images': [],
                    'conf_history': [], 'best_conf': 0.0
                })
                # Multi-ROI: Only save if detection center is inside any ROI polygon for this stream
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                inside_roi = is_any_roi(stream_id, (cx, cy))
                if inside_roi:
                    os.makedirs("captures", exist_ok=True)
                    img_path = f"captures/{time.strftime('%Y%m%d-%H%M%S', time.gmtime(time.time()+19800))}-{track_id}.jpg"
                    crop = save_crop_with_watermark(frame, (x1, y1, x2, y2), img_path)
                    if crop is None:
                        continue
                    track_data[track_id]['images'].append(img_path)
                    track_data[track_id]['conf_history'].append(conf)
                    track_data[track_id]['best_conf'] = conf
                    if conf >= 0.85:
                        threading.Thread(
                            target=send_webhook,
                            args=(track_id, conf, int(duration), track_data[track_id]['images']),
                            daemon=True
                        ).start()
                track_data[track_id]['last_seen'] = now
                color = (0, 255, 0) if conf > 0.7 else (255, 0, 0) if conf > 0.4 else (203, 192, 255)
                label = f"ID:{track_id} {int(conf*100)}% {int(duration)}s"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)    
            # FPS and overlay
            if 'frame_times' not in locals():
                frame_times = defaultdict(list)
            frame_times[stream_id].append(time.time())
            frame_times[stream_id] = frame_times[stream_id][-30:]
            stream_fps = 0.0
            if len(frame_times[stream_id]) >= 2:
                deltas = np.diff(frame_times[stream_id])
                avg_delta = np.mean(deltas)
                stream_fps = 1 / (avg_delta + 1e-6)
            overlay_text = f"FPS: {stream_fps:.1f} | Persons: {person_count}"
            (tw, th), _ = cv2.getTextSize(overlay_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            x = frame.shape[1] - tw - 10
            y = 30
            cv2.rectangle(frame, (x - 5, y - th - 5), (x + tw + 5, y + 5), (0, 0, 0), -1)
            cv2.putText(frame, overlay_text, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            _, jpeg = cv2.imencode('.jpg', frame)
            msg_b64 = base64.b64encode(jpeg).decode()
            # print(f"[SEND_IMAGE] stream_id={stream_id} jpeg_shape={jpeg.shape} jpeg_bytes={len(jpeg.tobytes())} b64_len={len(msg_b64)}")
            msg = json.dumps({
                "stream_id": stream_id,
                "image": msg_b64
            })
            q = broadcast_queues.get("default")
            if q:
                while q.full():
                    try:
                        q.get_nowait()
                        # print("Cleared broadcast queue")
                    except queue.Empty:
                        break
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    print(f"[{stream_id}] Failed to enqueue broadcast frame.")
        
        
                    q.put_nowait(msg)
                except queue.Full:
                    print(f"[{stream_id}] Failed to enqueue broadcast frame.")
        