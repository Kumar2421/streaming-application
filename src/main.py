import threading, uvicorn, asyncio, queue
import os, sys
from fastapi import FastAPI, Request, HTTPException
from fastapi.websockets import WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles 
from pathlib import Path
import json
import logging
import glob
from config import get_camera_sources # Assuming this is a fast, non-blocking function
from rstp import gstreamer_reader, shared_queue, stop_flag
from collecter import global_batch_collector, frame_processor, frame_queues
from tracker import run_yolo_batch, trackers, stop_all_trackers, clear_broadcast_queues
from tracker_analisis import run_analytics_pipeline, load_homography_maps, save_homography_matrix, get_all_homography_matrices, delete_homography_matrix, calculate_homography_from_points, get_timeline_data, get_detection_peaks
from boxmot.tracker_zoo import create_tracker, get_tracker_config
import tracker

analytics_broadcast_queues = {}
import torch
import cv2
import time
import psutil

# Disable Uvicorn access logs
uvicorn_access = logging.getLogger("uvicorn.access")
uvicorn_access.disabled = True

# Configure logger for our application
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
logger.addHandler(handler)

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace "*" with your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

broadcast_queues = {"default": queue.Queue(maxsize=100)}
shared_queue = queue.Queue(maxsize=500)  # Increased size
stop_flag = threading.Event()
MODEL_AND_TRACKER_SELECTION = Path("/mnt/additional-disk/boxmot/model_and_tracker_selection.json")
ROIS_JSON_PATH = Path("/mnt/additional-disk/boxmot/rois.json")
stream_rois = {}
settingfile = Path("/mnt/additional-disk/boxmot/stream_settings.json")

# --- Static Files Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "src" / "web"
STATIC_DIR = WEB_DIR / "static"
STATIC_CSS_DIR = STATIC_DIR / "css"
CAPTURES_DIR = BASE_DIR / "src" / "captures"
VEHICLE_DIR = BASE_DIR / "src" / "vehicle_detections"
SAFETY_DETECTIONS_DIR = BASE_DIR / "src" / "safty_detections"
FIRE_DETECTION_DIR = BASE_DIR / "src" / "firededuction"
LEGACY_CAPTURES_DIR = BASE_DIR / "captures"  # Backward compatibility

# Ensure required directories exist (even if not yet populated)
for directory in [STATIC_DIR, STATIC_CSS_DIR, CAPTURES_DIR, VEHICLE_DIR, SAFETY_DETECTIONS_DIR, FIRE_DETECTION_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Mount static files if static dir exists
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Mount captures directories for image serving
if CAPTURES_DIR.exists():
    app.mount("/captures", StaticFiles(directory=str(CAPTURES_DIR)), name="src/captures")
if SAFETY_DETECTIONS_DIR.exists():
    app.mount("/safty_detections", StaticFiles(directory=str(SAFETY_DETECTIONS_DIR)), name="src/safty_detections")
if FIRE_DETECTION_DIR.exists():
    app.mount("/firededuction", StaticFiles(directory=str(FIRE_DETECTION_DIR)), name="src/firededuction")
if VEHICLE_DIR.exists():
    app.mount("/vehicle_detections", StaticFiles(directory=str(VEHICLE_DIR)), name="src/vehicle_detections")
if LEGACY_CAPTURES_DIR.exists():
    app.mount("/legacy_captures", StaticFiles(directory=str(LEGACY_CAPTURES_DIR)), name="captures_legacy")

# Global queue for frame processing
from rstp import shared_queue

# Global event to signal threads to stop
stop_flag = stop_flag or threading.Event()

# --- Performance thread caps and cuDNN autotune ---
try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = True
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass
except Exception:
    pass
# --- Global restart_pm2 function ---
def restart_pm2_background():
    """
    Restarts the PM2 process in a separate thread.
    This should be called when you want to restart the entire FastAPI application
    via PM2, not just the internal pipeline.
    """
    import subprocess
    # Give the response time to go out before restarting PM2
    # This might cause the frontend to get the response before the server goes down.
    # The frontend will then reload.
    time.sleep(2) 
    try:
        logger.info("[PM2] Attempting to restart boxmot-server...")
        subprocess.run(["pm2", "restart", "boxmot-server"], check=True)
        logger.info("[PM2] boxmot-server restarted successfully.")
    except Exception as e:
        pass


def memory_monitor(threshold_percent=85, check_interval=10):
    """
    Monitor system memory and restart pipeline if usage exceeds threshold.
    """
    while True:
        try:
            mem = psutil.virtual_memory()
            if mem.percent >= threshold_percent:
                logger.warning(f"[RAM MONITOR] Memory usage high: {mem.percent}%. Attempting to restart pipeline...")
                
                time.sleep(15)  # Cooldown after restart attempt
            else:
                time.sleep(check_interval)
        except Exception as e:
            time.sleep(check_interval)


def get_setting(key, default=None):
    if MODEL_AND_TRACKER_SELECTION.exists():
        try:
            data = json.loads(MODEL_AND_TRACKER_SELECTION.read_text())
            return data.get(key, default)
        except Exception as e:
            return default
    return default


def set_setting(key, value):
    data = {}
    if MODEL_AND_TRACKER_SELECTION.exists():
        try:
            data = json.loads(MODEL_AND_TRACKER_SELECTION.read_text())
        except Exception as e:
            data = {}
    data[key] = value
    try:
        MODEL_AND_TRACKER_SELECTION.write_text(json.dumps(data, indent=2))
    except Exception as e:
        pass


async def _set_model_and_restart_pipeline(model: str):
    """Internal function to set model and restart pipeline."""
    logger.info(f"[SET MODEL] Setting model to: {model}")
    set_setting("model", model)
    await restart_pipeline_internal() # Use the internal restart logic

@app.post("/set_model")
async def set_model(request: Request):
    data = await request.json()
    model = data.get("model")
    if not model:
        return JSONResponse({"error": "Missing model"}, status_code=400)
    
    # Run the async function in the background
    asyncio.create_task(_set_model_and_restart_pipeline(model))
    return JSONResponse({"status": "ok", "message": f"Model change to '{model}' initiated. Pipeline restarting in background."}, status_code=200)

async def _set_tracker_and_restart_pipeline(tracker: str):
    """Internal function to set tracker and restart pipeline."""
    set_setting("tracker", tracker)
    await restart_pipeline_internal() # Use the internal restart logic

@app.post("/set_tracker")
async def set_tracker(request: Request):
    data = await request.json()
    tracker = data.get("tracker")
    if not tracker:
        return JSONResponse({"error": "Missing tracker"}, status_code=400)
    
    # Run the async function directly as a task
    asyncio.create_task(_set_tracker_and_restart_pipeline(tracker))
    return JSONResponse({"status": "ok", "message": f"Tracker change to '{tracker}' initiated. Pipeline restarting in background."}, status_code=200)


@app.post("/save_settings")
async def save_settings(request: Request):
    try:
        data = await request.json()

        stream_name = data.get("name")
        stream_url = data.get("value")
        
        # Input validation
        if not stream_name or not stream_url:
            return JSONResponse({"error": "Missing required fields: name and value are required"}, status_code=400)
        if not isinstance(stream_name, str) or not isinstance(stream_url, str):
            return JSONResponse({"error": "Invalid input types: name and value must be strings"}, status_code=400)
        stream_name = stream_name.strip()
        stream_url = stream_url.strip()
        # Allow video file paths without protocol prefix
        if not (stream_url.startswith(('rtsp://', 'http://', 'https://', 'rtmp://', 'file://')) or 
                stream_url.endswith(('.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv')) or
                os.path.exists(stream_url)):
            return JSONResponse({"error": "Invalid stream URL. Must start with rtsp://, http://, https://, rtmp://, file://, or be a valid video file path"}, status_code=400)
        settingfile.parent.mkdir(parents=True, exist_ok=True)
        temp_file = settingfile.with_suffix('.tmp')
        existing = {"streams": {}}
        if settingfile.exists():
            try:
                with open(settingfile, 'r') as f:
                    existing = json.load(f)
                if not isinstance(existing, dict):
                    raise ValueError("Invalid settings format")
                if 'streams' not in existing or not isinstance(existing['streams'], dict):
                    existing['streams'] = {}
            except (json.JSONDecodeError, ValueError) as e:
                existing = {"streams": {}}
        existing['streams'][stream_name] = stream_url
        try:
            with open(temp_file, 'w') as f:
                json.dump(existing, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            if os.name == 'nt':
                if settingfile.exists():
                    os.remove(settingfile)
            os.replace(temp_file, settingfile)
            return JSONResponse({
                "status": "ok", 
                "message": "Stream settings saved successfully",
                "streams": existing['streams']
            }, status_code=200)
        except Exception as e:
            if temp_file.exists():
                try:
                    temp_file.unlink()
                except Exception as cleanup_e:
                    pass
            raise e
    except json.JSONDecodeError:
        return JSONResponse({"error": "Invalid JSON data"}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": "Failed to save settings. Please try again."}, status_code=500)

# === Web UI ===
@app.post("/save_rois")
async def save_rois(request: Request):
    """Accept and update named ROI polygons per stream."""
    try:
        data = await request.json()
        if not isinstance(data, dict):
            return JSONResponse({"error": "Invalid format"}, status_code=400)

        validated_data = {}
        for stream_id, named_polys in data.items():
            if not isinstance(named_polys, dict):
                return JSONResponse({"error": f"Expected dict of named polygons for {stream_id}"}, status_code=400)

            validated_polys = {}
            for name, poly in named_polys.items():
                if not (isinstance(poly, list) and all(isinstance(pt, list) and len(pt) == 2 for pt in poly)):
                    return JSONResponse({"error": f"Invalid polygon format for {stream_id}.{name}"}, status_code=400)
                validated_polys[name] = [(float(x), float(y)) for x, y in poly]

            validated_data[stream_id] = validated_polys

        # Update in-memory storage
        for stream_id, named_polys in validated_data.items():
            if not named_polys:
                if stream_id in stream_rois:
                    del stream_rois[stream_id]
            else:
                if stream_id not in stream_rois:
                    stream_rois[stream_id] = {}
                stream_rois[stream_id].update(named_polys)

        def save_rois_to_disk_sync():
            """Synchronous function to save ROIs to disk."""
            try:
                temp_path = f"{ROIS_JSON_PATH}.tmp"
                with open(temp_path, "w") as f:
                    json.dump(
                        {k: {n: list(map(list, p)) for n, p in v.items()}
                         for k, v in stream_rois.items()},
                        f,
                        separators=(',', ':')
                    )
                temp_path = Path(temp_path)
                if temp_path.exists():
                    temp_path.replace(ROIS_JSON_PATH)
            except Exception as e:
                pass

        # Run disk I/O in a separate thread using asyncio.to_thread
        asyncio.create_task(asyncio.to_thread(save_rois_to_disk_sync))

        return JSONResponse({
            "status": "rois updated",
            "num_streams_with_rois": len(stream_rois),
            "rois": {k: {n: list(map(list, p)) for n, p in v.items()} for k, v in stream_rois.items()} # Return for debugging
        }, status_code=200)
    except Exception as e:
        return JSONResponse({"error": f"Failed to save ROIs: {e}"}, status_code=500)


@app.get("/load_rois")
async def load_rois():
    """Return current ROI polygons for all streams as JSON."""
    global stream_rois # Ensure we can modify the global stream_rois variable
    try:
        if ROIS_JSON_PATH.exists():
            with open(str(ROIS_JSON_PATH), "r") as f:
                loaded_data = json.load(f)
                # Convert loaded lists back to tuples for internal consistency
                stream_rois = {
                    s_id: {
                        name: [(float(x), float(y)) for x, y in poly]
                        for name, poly in named_polys.items()
                    }
                    for s_id, named_polys in loaded_data.items()
                }
                return JSONResponse(loaded_data, status_code=200) # Return raw loaded data (lists of lists) to client
        else:
            # If file doesn't exist, create an empty one and return empty dict
            with open(str(ROIS_JSON_PATH), "w") as f:
                f.write("{}")
            stream_rois = {} # Ensure in-memory is also empty
            return JSONResponse({}, status_code=200)
    except json.JSONDecodeError as e:
        try:
            ROIS_JSON_PATH.rename(ROIS_JSON_PATH.with_suffix(".json.bak"))
            with open(str(ROIS_JSON_PATH), "w") as f:
                f.write("{}")
            stream_rois = {}
            return JSONResponse({}, status_code=200)
        except Exception as e2:
            stream_rois = {}
            return JSONResponse({}, status_code=500) # Return 500 if recovery also fails
    except Exception as e:
        stream_rois = {}
        return JSONResponse({}, status_code=500)


@app.get("/")
async def index():
    html = (WEB_DIR / "index.html").read_text()
    return HTMLResponse(html)

@app.get("/streams")
async def get_all_streams():
    """Endpoint to get a list of all configured camera streams (not just active)."""
    try:
        # Read from stream_settings.json directly
        settings_path = Path("/mnt/additional-disk/boxmot/stream_settings.json")
        if settings_path.exists():
            with open(settings_path, 'r') as f:
                data = json.load(f)
                if 'streams' in data and isinstance(data['streams'], dict):
                    return JSONResponse(list(data['streams'].keys()), status_code=200)
        return JSONResponse([], status_code=200)
    except Exception as e:
        return JSONResponse({"error": f"Failed to get streams: {str(e)}"}, status_code=500)

@app.websocket("/ws")
async def video_websocket(websocket: WebSocket):
    """"
    WebSocket endpoint to stream video frames to the client.
    This endpoint accepts WebSocket connections and streams video frames"""

    await websocket.accept()
    logger.info("[WebSocket] Client connected")
    print(f"[DEBUG] Main video WebSocket connected")

    q = broadcast_queues["default"]
    print(f"[DEBUG] Using broadcast queue 'default', current size: {q.qsize()}")
    
    websocket_stats = {
        'messages_sent': 0,
        'queue_empty_count': 0,
        'send_errors': 0,
        'total_wait_time': 0.0,
        'total_send_time': 0.0,
        'last_debug_time': time.time()
    }
    
    while True:
        try:
            cycle_start_time = time.time()
            
            # Debug logging every 5 seconds
            if cycle_start_time - websocket_stats['last_debug_time'] > 5.0:
                if websocket_stats['messages_sent'] > 0:
                    avg_wait_time = websocket_stats['total_wait_time'] / websocket_stats['messages_sent']
                    avg_send_time = websocket_stats['total_send_time'] / websocket_stats['messages_sent']
                websocket_stats['last_debug_time'] = cycle_start_time
            
            # Queue get timing
            queue_start_time = time.time()
            # CORRECTED: Use asyncio.to_thread for synchronous queue.Queue.get()
            # This ensures the blocking call runs in a separate thread, not blocking the event loop.
            msg = await asyncio.to_thread(q.get, timeout=5)
            queue_wait_time = time.time() - queue_start_time
            websocket_stats['total_wait_time'] += queue_wait_time
            
            
            # WebSocket send timing
            send_start_time = time.time()
            # msg is already a JSON string from video_frame_distributor
            await websocket.send_text(msg)
            send_time = time.time() - send_start_time
            websocket_stats['total_send_time'] += send_time
            websocket_stats['messages_sent'] += 1
            
            total_cycle_time = time.time() - cycle_start_time
            
        except queue.Empty: # This specific exception is raised by q.get(timeout=X)
            websocket_stats['queue_empty_count'] += 1
            if websocket_stats['queue_empty_count'] % 100 == 1:  # Log every 100th empty
                print(f"[DEBUG] Main video queue empty {websocket_stats['queue_empty_count']} times")
            await asyncio.sleep(0.05) # Small sleep to prevent busy-waiting
        except WebSocketDisconnect: # Catch the specific disconnect exception
            logger.info("[WebSocket] Client disconnected gracefully.")
            break # Exit the loop on disconnect
        except Exception as e:
            websocket_stats['send_errors'] += 1
            print(f"[WEBSOCKET_DEBUG] WebSocket error (count: {websocket_stats['send_errors']}): {e}")
            break
    logger.info("[WebSocket] Client disconnected")

def safe_thread(target, *args):
    """
    Start a thread with exception handling.
    This function wraps the target function in a try-except block to log any exceptions that occur.
    """
    def wrapper():
        try:
            target(*args)
        except Exception as e:
            pass
    
    t = threading.Thread(target=wrapper, daemon=True)
    t.start()
    return t  # Return thread object if needed for tracking

def stop_all():
    """
    Stop all threads and clear state for the pipeline.
    This function should be synchronous as it's called within asyncio.to_thread.
    """
    stop_all_trackers()
    clear_broadcast_queues(broadcast_queues)



def video_frame_distributor():
    """Distribute frames from frame_queues to main video broadcast queue"""
    import cv2
    import base64
    import json
    import numpy as np
    from collecter import frame_queues
    
    print(f"[DEBUG] Video frame distributor started")
    frame_count = 0
    last_debug_time = time.time()
    stream_fps = {}
    stream_last_time = {}
    stream_last_real_frame = {}
    while not stop_flag.is_set():
        try:
            frames_processed = 0
            current_time = time.time()
            
            # Debug logging every 5 seconds
            if current_time - last_debug_time > 5.0:
                active_queues = {k: v.qsize() for k, v in frame_queues.items()}
                print(f"[DEBUG] Video distributor - Active frame queues: {active_queues}")
                last_debug_time = current_time
            
            # Check each stream's frame queue
            for stream_id in list(frame_queues.keys()):
                fq = frame_queues[stream_id]
                latest_frame = None
                frames_drained = 0
                while True:
                    try:
                        timestamp, frame_data = fq.get_nowait()
                        latest_frame = (timestamp, frame_data)
                        frames_drained += 1
                    except queue.Empty:
                        break
                # If we got a frame, send it to broadcast
                if latest_frame:
                    timestamp, frame_data = latest_frame
                    frame_count += 1
                    frames_processed += 1
                    stream_last_real_frame[stream_id] = current_time
                    # Calculate FPS
                    if stream_id in stream_last_time:
                        dt = timestamp - stream_last_time[stream_id]
                        if dt > 0:
                            stream_fps[stream_id] = 1.0 / dt
                    stream_last_time[stream_id] = timestamp
                    fps = int(stream_fps.get(stream_id, 0))
                    # Encode frame for web
                    _, jpeg = cv2.imencode('.jpg', frame_data)
                    frame_data_for_web = json.dumps({
                        'stream_id': stream_id,
                        'timestamp': timestamp,
                        'image': base64.b64encode(jpeg).decode('utf-8'),
                        'fps': fps,
                        'person_count': 0  # Default to 0, can be updated by analytics
                    })
                    try:
                        broadcast_queues["default"].put_nowait(frame_data_for_web)
                        if frame_count % 50 == 1:
                            print(f"[DEBUG] Sent frame #{frame_count} from {stream_id} to main video broadcast (drained {frames_drained} frames)")
                    except queue.Full:
                        pass
                # If no real frame, do nothing (do NOT send black frame)
            if frames_processed == 0:
                time.sleep(0.01)
        except Exception as e:
            print(f"[VIDEO_DISTRIBUTOR] Error: {e}")
            time.sleep(0.1)

def start_all():
    print(f"[DEBUG] Starting all threads...")
    
    num_frame_processors = 4
    frame_proc_threads = []
    for i in range(num_frame_processors):
        thread = threading.Thread(
            target=frame_processor,
            args=(shared_queue, stop_flag),
            daemon=True,
            name=f"FrameProcessor-{i}"
        )
        thread.start()
        frame_proc_threads.append(thread)
    print(f"[DEBUG] Started {len(frame_proc_threads)} frame processor threads")
    
    collector_thread = threading.Thread(
        target=global_batch_collector,
        daemon=True,
        name="BatchCollectorThread"
    )
    collector_thread.start()
    print(f"[DEBUG] Started batch collector thread")
    
    # The video_frame_distributor is redundant because render_and_send in tracker.py
    # already sends the processed frames to the UI. Running both creates a race condition.
    # Disabling this simplifies the data flow and fixes the garbled/black frame issue.
    # video_dist_thread = threading.Thread(
    #     target=video_frame_distributor,
    #     daemon=True,
    #     name="VideoDistributorThread"
    # )
    # video_dist_thread.start()
    # print(f"[DEBUG] Started video frame distributor thread")
    
    yolo_thread = threading.Thread(
        target=run_yolo_batch,
        args=(broadcast_queues, analytics_broadcast_queues),
        daemon=True,
        name="YOLOBatchThread"
    )
    yolo_thread.start()
    print(f"[DEBUG] Started YOLO batch thread")
    
    try:
        cam_sources = get_camera_sources()
        print(f"[DEBUG] Found {len(cam_sources)} camera sources: {list(cam_sources.keys())}")
        for stream_id, rtsp_url in cam_sources.items():
            print(f"[DEBUG] Starting GStreamer reader for {stream_id}: {rtsp_url}")
            thread = threading.Thread(
                target=gstreamer_reader,
                args=(rtsp_url, stream_id),
                daemon=True,
                name=f"FFmpegReader-{stream_id}"
            )
            thread.start()
            time.sleep(0.2)
        print(f"[DEBUG] All stream readers started")
    except Exception as e:
        print(f"[DEBUG] Error starting camera sources: {e}")
        pass


async def restart_pipeline_internal():

    # Run stop_all and start_all in a separate thread to avoid blocking the event loop
    await asyncio.to_thread(stop_all)
    
    # Reload settings to get the latest streams
    # This part is still synchronous file I/O, but usually fast.
    # If settingfile.read_text() is slow, it could also be moved to asyncio.to_thread
    if settingfile.exists():
        try:
            settings = json.loads(settingfile.read_text())
            if 'streams' in settings:
             
                pass
        except Exception as e:
            pass
    
    await asyncio.to_thread(start_all)

@app.post("/restart_pipeline")
async def restart_pipeline():
    """
    Endpoint to trigger a pipeline restart.
    This endpoint returns immediately, and the restart happens in the background.
    """
    logger.info("Received request to /restart_pipeline. Initiating background restart...")
    # Schedule the actual restart logic to run in a separate thread
    asyncio.create_task(restart_pipeline_internal())
    
    # Optionally, if you want to restart the entire application via PM2:
    # threading.Thread(target=restart_pm2_background, daemon=True).start()
    
    return JSONResponse({"status": "success", "message": "Pipeline restart initiated in background."}, status_code=200)

@app.get("/get_settings")
async def get_settings():
    """Return the current settings including saved streams"""
    try:
        settings = {}
        if settingfile.exists():
            try:
                settings = json.loads(settingfile.read_text())
            except json.JSONDecodeError as e:
                settings = {}
        return JSONResponse(settings, status_code=200)
    except Exception as e:
        return JSONResponse({"error": f"Failed to get settings: {str(e)}"}, status_code=500)

# === Image Gallery Endpoints ===
@app.get("/api/gallery/streams")
def get_gallery_streams():
    """Get list of available stream folders with image counts (supports legacy path)."""
    try:
        streams = []
        # Prefer primary captures dir
        if CAPTURES_DIR.exists():
            for stream_folder in CAPTURES_DIR.iterdir():
                if stream_folder.is_dir() and stream_folder.name.startswith("stream_"):
                    stream_id = stream_folder.name.replace("stream_", "")
                    image_files = list(stream_folder.glob("*.jpg"))
                    count = len(image_files)
                    # If empty, also check legacy
                    if count == 0 and LEGACY_CAPTURES_DIR.exists():
                        legacy_folder = LEGACY_CAPTURES_DIR / stream_folder.name
                        if legacy_folder.exists():
                            count = len(list(legacy_folder.glob("*.jpg")))
                    streams.append({
                        "stream_id": stream_id,
                        "image_count": count,
                        "folder_name": stream_folder.name,
                        "type": "stream"
                    })
        # Also include streams that only exist in legacy path
        if LEGACY_CAPTURES_DIR.exists():
            for stream_folder in LEGACY_CAPTURES_DIR.iterdir():
                if stream_folder.is_dir() and stream_folder.name.startswith("stream_"):
                    stream_id = stream_folder.name.replace("stream_", "")
                    # Skip if already added
                    if any(s["stream_id"] == stream_id for s in streams):
                        continue
                    count = len(list(stream_folder.glob("*.jpg")))
                    streams.append({
                        "stream_id": stream_id,
                        "image_count": count,
                        "folder_name": stream_folder.name,
                        "type": "stream"
                    })
        return {"streams": streams}
    except Exception as e:
        logger.error(f"Error getting gallery streams: {e}")
        return {"error": str(e)}, 500

@app.get("/api/safety/gallery")
def get_safety_detections():
    """Get list of safety detection images from safty_detections and firededuction folders."""
    try:
        safety_dirs = {
            "safty_detections": "Safety Detections",
            "firededuction": "Fire Detections"
        }
        
        detections = []
        base_dir = Path(__file__).parent
        
        for dir_name, display_name in safety_dirs.items():
            dir_path = base_dir / dir_name
            if dir_path.exists() and dir_path.is_dir():
                image_files = list(dir_path.glob("*.jpg")) + list(dir_path.glob("*.jpeg")) + list(dir_path.glob("*.png"))
                count = len(image_files)
                if count > 0:
                    # Get creation time of the most recent file
                    latest_file = max(image_files, key=lambda x: x.stat().st_mtime, default=None)
                    latest_time = latest_file.stat().st_mtime if latest_file else None
                    
                    detections.append({
                        "id": dir_name,
                        "name": display_name,
                        "image_count": count,
                        "latest_image": latest_time,
                        "path": str(dir_path.relative_to(base_dir))
                    })
        
        # Sort by most recent first
        detections.sort(key=lambda x: x.get("latest_time", 0), reverse=True)
        return {"detections": detections}
    except Exception as e:
        logger.error(f"Error getting safety detections: {e}")
        return {"error": str(e)}, 500

@app.get("/api/safety/images/{detection_type}")
def get_safety_images(detection_type: str, page: int = 1, limit: int = 50):
    """Get paginated images from a specific safety detection folder."""
    try:
        valid_dirs = ["safty_detections", "firededuction"]
        if detection_type not in valid_dirs:
            return {"error": "Invalid detection type"}, 400
            
        base_dir = Path(__file__).parent
        detection_dir = base_dir / detection_type
        
        if not detection_dir.exists() or not detection_dir.is_dir():
            return {"images": [], "total": 0, "page": page, "total_pages": 0}
        
        # Get all image files
        image_files = list(detection_dir.glob("*.jpg")) + \
                     list(detection_dir.glob("*.jpeg")) + \
                     list(detection_dir.glob("*.png"))
        
        # Sort by modification time (newest first)
        image_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        
        # Pagination
        total = len(image_files)
        total_pages = (total + limit - 1) // limit
        start_idx = (page - 1) * limit
        end_idx = start_idx + limit
        
        # Get current page images
        page_images = image_files[start_idx:end_idx]
        
        # Prepare response
        images = []
        for img_path in page_images:
            stat = img_path.stat()
            images.append({
                "name": img_path.name,
                "path": f"/{detection_type}/{img_path.name}",
                "size": stat.st_size,
                "modified": stat.st_mtime
            })
        
        return {
            "images": images,
            "total": total,
            "page": page,
            "total_pages": total_pages,
            "detection_type": detection_type,
            "detection_name": "Safety Detections" if detection_type == "safty_detections" else "Fire Detections"
        }
    except Exception as e:
        logger.error(f"Error getting safety images: {e}")
        return {"error": str(e)}, 500
        return {"streams": [], "error": str(e)}

# === Vehicle Plates Endpoints ===
@app.get("/api/vehicles/images")
def get_vehicle_images(page: int = 1, limit: int = 50):
    """List plate images from src/vehicle_detections/plates with pagination and dedup by filename."""
    try:
        plates_dir = VEHICLE_DIR / "plates"
        if not plates_dir.exists():
            return {"images": [], "total": 0, "page": page, "limit": limit}

        files = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            files.extend(plates_dir.glob(ext))
        # Newest first
        files = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)

        # Dedup by filename stem
        seen = set()
        unique = []
        for p in files:
            key = p.stem
            if key in seen:
                continue
            seen.add(key)
            ts = "Unknown"
            name = p.stem
            if len(name) >= 15 and name[8:9] == '-':
                ts = name
            unique.append({
                "filename": p.name,
                "path": f"/vehicle_detections/plates/{p.name}",
                "timestamp": ts,
                "size": p.stat().st_size
            })

        total = len(unique)
        start = max(0, (page - 1) * limit)
        end = start + limit
        return {
            "images": unique[start:end],
            "total": total,
            "page": page,
            "limit": limit,
            "total_pages": (total + limit - 1) // limit
        }
    except Exception as e:
        logger.error(f"Error getting vehicle images: {e}")
        return {"images": [], "total": 0, "page": page, "limit": limit, "error": str(e)}

@app.get("/api/vehicles/pairs")
def get_vehicle_image_pairs(page: int = 1, limit: int = 50):
    """Return only duplicate images that exist in BOTH plates and frames folders, paired per filename stem.
    Each item contains paths for plate and frame so UI can render a single grid card with two images.
    """
    try:
        plates_dir = VEHICLE_DIR / "plates"
        frames_dir = VEHICLE_DIR / "frames"
        if not plates_dir.exists() or not frames_dir.exists():
            return {"images": [], "total": 0, "page": page, "limit": limit}

        def collect(dirp):
            items = {}
            for ext in ("*.jpg", "*.jpeg", "*.png"):
                for p in dirp.glob(ext):
                    stem = p.stem
                    stat = p.stat()
                    items[stem] = {"name": p.name, "path": p, "mtime": stat.st_mtime, "size": stat.st_size}
            return items

        plates = collect(plates_dir)
        frames = collect(frames_dir)

        common_stems = set(plates.keys()) & set(frames.keys())
        # Build paired list, sorted by latest mtime (either side)
        pairs = []
        for stem in common_stems:
            plate = plates[stem]
            frame = frames[stem]
            timestamp = stem  # stem is already in YYYYMMDD-HHMMSS
            pairs.append({
                "stem": stem,
                "timestamp": timestamp,
                "plate": {
                    "filename": plate["name"],
                    "path": f"/vehicle_detections/plates/{plate['name']}",
                    "size": plate["size"],
                },
                "frame": {
                    "filename": frame["name"],
                    "path": f"/vehicle_detections/frames/{frame['name']}",
                    "size": frame["size"],
                },
                "mtime": max(plate["mtime"], frame["mtime"]) 
            })

        pairs.sort(key=lambda x: x["mtime"], reverse=True)
        total = len(pairs)
        start = max(0, (page - 1) * limit)
        end = start + limit
        return {
            "images": [{k: v for k, v in pair.items() if k != "mtime"} for pair in pairs[start:end]],
            "total": total,
            "page": page,
            "limit": limit,
            "total_pages": (total + limit - 1) // limit
        }
    except Exception as e:
        logger.error(f"Error getting vehicle image pairs: {e}")
        return {"images": [], "total": 0, "page": page, "limit": limit, "error": str(e)}
@app.get("/api/gallery/images/{stream_id}")
def get_stream_images(stream_id: str, page: int = 1, limit: int = 50):
    """Get paginated images for a specific stream"""
    try:
        # Use the global CAPTURES_DIR that's mounted for static file serving
        # Find the actual folder on disk matching the stream_id
        stream_folder = None
        if CAPTURES_DIR.exists():
            for folder in CAPTURES_DIR.iterdir():
                if folder.is_dir() and folder.name.startswith("stream_") and folder.name.replace("stream_", "") == stream_id:
                    stream_folder = folder
                    break

        legacy_stream_folder = None
        if LEGACY_CAPTURES_DIR.exists():
            for folder in LEGACY_CAPTURES_DIR.iterdir():
                if folder.is_dir() and folder.name.startswith("stream_") and folder.name.replace("stream_", "") == stream_id:
                    legacy_stream_folder = folder
                    break

        if not stream_folder and not legacy_stream_folder:
            return {"images": [], "total": 0, "page": page, "limit": limit}

        # Get all image files sorted by modification time (newest first)
        image_files = []
        if stream_folder:
            image_files.extend(stream_folder.glob("*.jpg"))
        # If none in primary, fall back to legacy
        if not image_files and legacy_stream_folder:
            image_files.extend(legacy_stream_folder.glob("*.jpg"))
        image_files = sorted(image_files, key=lambda x: x.stat().st_mtime, reverse=True)

        total = len(image_files)
        start_idx = (page - 1) * limit
        end_idx = start_idx + limit
        page_files = image_files[start_idx:end_idx]

        images = []
        for img_file in page_files:
            filename = img_file.name
            parts = filename.replace('.jpg', '').split('-')

            timestamp = "Unknown"
            track_id = "Unknown"
            roi = "Unknown"
            duration = "Unknown"

            if len(parts) >= 4:
                timestamp = f"{parts[0]}-{parts[1]}"
                track_id = parts[2]
                roi = parts[3]
                if len(parts) >= 5 and parts[4].endswith('s'):
                    duration = parts[4]
                elif len(parts) == 4:
                    duration = "N/A"

            # Build correct URL based on which directory the file came from
            if stream_folder and img_file.is_relative_to(stream_folder):
                web_path = f"/captures/{img_file.parent.name}/{filename}"
            else:
                # Legacy path served under /legacy_captures
                web_path = f"/legacy_captures/{img_file.parent.name}/{filename}"

            images.append({
                "filename": filename,
                "path": web_path,           # This is the URL the browser will use
                "relative_path": f"{img_file.parent.name}/{filename}",
                "timestamp": timestamp,
                "track_id": track_id,
                "roi": roi,
                "duration": duration,
                "size": img_file.stat().st_size
            })

        return {
            "images": images,
            "total": total,
            "page": page,
            "limit": limit,
            "total_pages": (total + limit - 1) // limit
        }
    except Exception as e:
        logger.error(f"Error getting images for stream {stream_id}: {e}")
        return {"images": [], "total": 0, "page": page, "limit": limit, "error": str(e)}

@app.get("/gallery")
async def gallery_page():
    """Serve the main image gallery page"""
    try:
        with open(WEB_DIR / "gallery.html", "r") as f:
            return HTMLResponse(content=f.read(), media_type="text/html")
    except Exception as e:
        logger.error(f"Error serving gallery page: {e}")
        return HTMLResponse("<h1>Error loading gallery</h1><p>Please try again later.</p>", status_code=500)

@app.get("/safety-gallery.html")
async def safety_gallery_page():
    """Serve the safety detection gallery page"""
    try:
        with open(WEB_DIR / "safety-gallery.html", "r") as f:
            return HTMLResponse(content=f.read(), media_type="text/html")
    except Exception as e:
        logger.error(f"Error serving safety gallery page: {e}")
        return HTMLResponse("<h1>Error loading safety gallery</h1><p>Please try again later.</p>", status_code=500)

@app.get("/api/safety/image/{image_path:path}")
async def get_safety_image(image_path: str):
    """Serve a safety detection image by path"""
    try:
        # Security: Prevent directory traversal
        if '..' in image_path or image_path.startswith('/'):
            raise HTTPException(status_code=400, detail="Invalid image path")
            
        # Check in both safety detection directories
        for base_dir in [SAFETY_DETECTIONS_DIR, FIRE_DETECTION_DIR]:
            image_path_obj = base_dir / image_path
            if image_path_obj.exists() and image_path_obj.is_file():
                return FileResponse(image_path_obj)
                
        raise HTTPException(status_code=404, detail="Image not found")
    except Exception as e:
        logger.error(f"Error serving safety image {image_path}: {e}")
        raise HTTPException(status_code=500, detail="Error serving image")

@app.get("/analytics")
async def analytics_page():
    """Serve the analytics dashboard page"""
    return FileResponse(WEB_DIR / "tracker_analisis_dashboard.html")

@app.get("/advanced-analytics")
async def advanced_analytics_page():
    """Serve the advanced analytics dashboard page"""
    return FileResponse(WEB_DIR / "advanced_analytics_dashboard.html")

@app.get("/homography-setup")
async def homography_setup_page():
    """Serve the homography calibration page"""
    return FileResponse(WEB_DIR / "homography_setup.html")

# === Homography Management Endpoints ===
@app.get("/api/homography")
async def get_homography_matrices():
    """Get all homography matrices"""
    try:
        matrices = get_all_homography_matrices()
        return JSONResponse(matrices, status_code=200)
    except Exception as e:
        logger.error(f"Error getting homography matrices: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/api/homography/{stream_id}")
async def save_homography(stream_id: str, request: Request):
    """Save homography matrix for a stream"""
    try:
        data = await request.json()
        source_points = data.get("source_points")
        dest_points = data.get("dest_points")
        
        if not source_points or not dest_points:
            return JSONResponse({"error": "Missing source_points or dest_points"}, status_code=400)
        
        if len(source_points) != 4 or len(dest_points) != 4:
            return JSONResponse({"error": "Exactly 4 points required for each set"}, status_code=400)
        
        # Calculate homography matrix
        matrix = calculate_homography_from_points(source_points, dest_points)
        
        # Save the matrix
        success = save_homography_matrix(stream_id, matrix, source_points, dest_points)
        
        if success:
            return JSONResponse({
                "status": "success",
                "message": f"Homography matrix saved for stream {stream_id}",
                "matrix": matrix.tolist()
            }, status_code=200)
        else:
            return JSONResponse({"error": "Failed to save homography matrix"}, status_code=500)
            
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        logger.error(f"Error saving homography for stream {stream_id}: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.delete("/api/homography/{stream_id}")
async def delete_homography(stream_id: str):
    """Delete homography matrix for a stream"""
    try:
        success = delete_homography_matrix(stream_id)
        if success:
            return JSONResponse({
                "status": "success",
                "message": f"Homography matrix deleted for stream {stream_id}"
            }, status_code=200)
        else:
            return JSONResponse({"error": "Homography matrix not found"}, status_code=404)
    except Exception as e:
        logger.error(f"Error deleting homography for stream {stream_id}: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

# === Timeline Analytics Endpoints ===
@app.get("/api/timeline/{stream_id}")
async def get_stream_timeline(stream_id: str, hours_back: int = 24):
    """Get timeline data for a specific stream"""
    try:
        timeline_data = get_timeline_data(stream_id, hours_back)
        
        # Convert timestamps to readable format
        formatted_data = []
        for point in timeline_data:
            formatted_data.append({
                "timestamp": point["timestamp"],
                "time_str": time.strftime("%H:%M:%S", time.localtime(point["timestamp"])),
                "date_str": time.strftime("%Y-%m-%d", time.localtime(point["timestamp"])),
                "person_count": point["person_count"],
                "crowd_density": point["crowd_density"]
            })
        
        return JSONResponse({
            "stream_id": stream_id,
            "hours_back": hours_back,
            "data_points": len(formatted_data),
            "timeline": formatted_data
        }, status_code=200)
        
    except Exception as e:
        logger.error(f"Error getting timeline for stream {stream_id}: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/api/timeline/{stream_id}/peaks")
async def get_detection_peaks(stream_id: str, hours_back: int = 24, min_threshold: int = 5):
    """Get detection peaks (high activity periods) for a stream"""
    try:
        peaks = get_detection_peaks(stream_id, hours_back, min_threshold)
        
        return JSONResponse({
            "stream_id": stream_id,
            "hours_back": hours_back,
            "min_threshold": min_threshold,
            "peak_count": len(peaks),
            "peaks": peaks
        }, status_code=200)
        
    except Exception as e:
        logger.error(f"Error getting detection peaks for stream {stream_id}: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

# === Motion Detection Configuration Endpoints ===
@app.get("/api/motion/config")
async def get_motion_config():
    """Get current motion detection configuration"""
    try:
        config_path = Path("/mnt/additional-disk/boxmot/motion_config.json")
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
            return JSONResponse(config, status_code=200)
        else:
            # Return default configuration
            default_config = {
                "motion_threshold": 0.1,
                "motion_contour_area": 1000,
                "motion_frames": 3,
                "stationary_threshold": 0.8,
                "stationary_interval": 50,
                "masks": {"enabled": True, "auto_generate": False},
                "regions": {"enabled": True, "required_zones": ["entrance", "parking"]},
                "performance": {"max_fps": 30, "skip_frames": 1, "resize_factor": 0.5}
            }
            return JSONResponse(default_config, status_code=200)
    except Exception as e:
        logger.error(f"Error getting motion config: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/api/motion/config")
async def update_motion_config(request: Request):
    """Update motion detection configuration"""
    try:
        data = await request.json()
        config_path = Path("/mnt/additional-disk/boxmot/motion_config.json")
        
        # Validate configuration
        required_fields = ["motion_threshold", "motion_contour_area", "motion_frames"]
        for field in required_fields:
            if field not in data:
                return JSONResponse({"error": f"Missing required field: {field}"}, status_code=400)
        
        # Save configuration
        with open(config_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        return JSONResponse({
            "status": "success",
            "message": "Motion detection configuration updated successfully"
        }, status_code=200)
        
    except Exception as e:
        logger.error(f"Error updating motion config: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/api/motion/stats")
async def get_motion_stats():
    """Get motion detection statistics for all streams"""
    try:
        # This would typically come from the motion detection modules
        # For now, return mock data structure
        stats = {}
        for stream_id in ['cam1', 'cam2', 'cam3', 'cam4', 'cam5']:
            stats[stream_id] = {
                "frames_processed": 0,
                "motion_detected": 0,
                "frames_skipped": 0,
                "motion_percentage": 0.0,
                "fps": 0.0,
                "uptime": 0.0
            }
        
        return JSONResponse(stats, status_code=200)
        
    except Exception as e:
        logger.error(f"Error getting motion stats: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/api/timeline/{stream_id}/summary")
async def get_timeline_summary(stream_id: str, hours_back: int = 24):
    """Get summary statistics for a stream's timeline"""
    try:
        timeline_data = get_timeline_data(stream_id, hours_back)
        
        if not timeline_data:
            return JSONResponse({
                "stream_id": stream_id,
                "hours_back": hours_back,
                "summary": {
                    "total_points": 0,
                    "avg_person_count": 0,
                    "max_person_count": 0,
                    "avg_crowd_density": 0,
                    "max_crowd_density": 0,
                    "peak_hours": []
                }
            }, status_code=200)
        
        person_counts = [point["person_count"] for point in timeline_data]
        crowd_densities = [point["crowd_density"] for point in timeline_data]
        
        # Calculate hourly averages
        hourly_data = {}
        for point in timeline_data:
            hour = time.strftime("%H", time.localtime(point["timestamp"]))
            if hour not in hourly_data:
                hourly_data[hour] = []
            hourly_data[hour].append(point["person_count"])
        
        peak_hours = []
        for hour, counts in hourly_data.items():
            avg_count = sum(counts) / len(counts)
            if avg_count > sum(person_counts) / len(person_counts) * 1.2:  # 20% above average
                peak_hours.append({
                    "hour": hour,
                    "avg_count": round(avg_count, 1),
                    "data_points": len(counts)
                })
        
        peak_hours.sort(key=lambda x: x["avg_count"], reverse=True)
        
        return JSONResponse({
            "stream_id": stream_id,
            "hours_back": hours_back,
            "summary": {
                "total_points": len(timeline_data),
                "avg_person_count": round(sum(person_counts) / len(person_counts), 1),
                "max_person_count": max(person_counts),
                "avg_crowd_density": round(sum(crowd_densities) / len(crowd_densities), 3),
                "max_crowd_density": max(crowd_densities),
                "peak_hours": peak_hours[:5]  # Top 5 peak hours
            }
        }, status_code=200)
        
    except Exception as e:
        logger.error(f"Error getting timeline summary for stream {stream_id}: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

# === Advanced Analytics Endpoints ===
@app.get("/api/advanced-analytics/{stream_id}/summary")
async def get_advanced_analytics_summary(stream_id: str, hours_back: int = 24):
    """Get comprehensive analytics summary for advanced dashboard"""
    try:
        timeline_data = get_timeline_data(stream_id, hours_back)
        
        if not timeline_data:
            return JSONResponse({
                "stream_id": stream_id,
                "hours_back": hours_back,
                "summary": {
                    "current_count": 0,
                    "average_count": 0.0,
                    "maximum_count": 0,
                    "total_detected": 0,
                    "peak_hours": [],
                    "alert_history": [],
                    "occupancy_trends": []
                }
            }, status_code=200)
        
        person_counts = [point["person_count"] for point in timeline_data]
        crowd_densities = [point["crowd_density"] for point in timeline_data]
        
        # Calculate hourly statistics
        hourly_data = {}
        for point in timeline_data:
            hour = time.strftime("%H", time.localtime(point["timestamp"]))
            if hour not in hourly_data:
                hourly_data[hour] = []
            hourly_data[hour].append(point["person_count"])
        
        peak_hours = []
        for hour, counts in hourly_data.items():
            avg_count = sum(counts) / len(counts)
            if avg_count > sum(person_counts) / len(person_counts) * 1.2:
                peak_hours.append({
                    "hour": hour,
                    "avg_count": round(avg_count, 1),
                    "data_points": len(counts),
                    "max_count": max(counts)
                })
        
        peak_hours.sort(key=lambda x: x["avg_count"], reverse=True)
        
        # Generate alert history (mock data for now)
        alert_history = []
        for i, point in enumerate(timeline_data[-10:]):  # Last 10 points
            if point["person_count"] > sum(person_counts) / len(person_counts) * 1.5:
                alert_history.append({
                    "timestamp": point["timestamp"],
                    "time_str": time.strftime("%H:%M", time.localtime(point["timestamp"])),
                    "type": "High Density",
                    "severity": "high" if point["person_count"] > sum(person_counts) / len(person_counts) * 2 else "medium",
                    "count": point["person_count"]
                })
        
        # Occupancy trends (hourly averages)
        occupancy_trends = []
        for hour in sorted(hourly_data.keys()):
            counts = hourly_data[hour]
            occupancy_trends.append({
                "hour": hour,
                "avg_occupancy": round(sum(counts) / len(counts), 1),
                "max_occupancy": max(counts),
                "data_points": len(counts)
            })
        
        return JSONResponse({
            "stream_id": stream_id,
            "hours_back": hours_back,
            "summary": {
                "current_count": person_counts[-1] if person_counts else 0,
                "average_count": round(sum(person_counts) / len(person_counts), 1),
                "maximum_count": max(person_counts),
                "total_detected": sum(person_counts),
                "peak_hours": peak_hours[:5],
                "alert_history": alert_history,
                "occupancy_trends": occupancy_trends
            }
        }, status_code=200)
        
    except Exception as e:
        logger.error(f"Error getting advanced analytics summary for stream {stream_id}: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/api/advanced-analytics/{stream_id}/detections")
async def get_detection_details(stream_id: str):
    """Get detailed detection information for advanced dashboard"""
    try:
        # This would typically come from the current analytics data
        # For now, return mock data structure
        return JSONResponse({
            "stream_id": stream_id,
            "detections": [],
            "zones": [],
            "timestamp": time.time()
        }, status_code=200)
        
    except Exception as e:
        logger.error(f"Error getting detection details for stream {stream_id}: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

analytics_subscribers = {}
analytics_producer_tasks = {}

async def analytics_producer(stream_id: str):
    """
    This producer gets data from the central analytics queue and sends it
    to all subscribers (WebSocket clients) for a specific stream_id.
    """
    print(f"[Analytics Producer] Starting for stream: {stream_id}")
    q = analytics_broadcast_queues.get(stream_id)
    if not q:
        print(f"[Analytics Producer] No queue found for {stream_id}, waiting...")
        # Wait longer for the tracker to create the queue
        for i in range(10):  # Wait up to 10 seconds
            await asyncio.sleep(1)
            q = analytics_broadcast_queues.get(stream_id)
            if q:
                break
        if not q:
            print(f"[Analytics Producer] Queue for {stream_id} still not available after 10s. Exiting.")
            return

    while stream_id in analytics_subscribers and analytics_subscribers[stream_id]:
        try:
            data = await asyncio.wait_for(asyncio.to_thread(q.get), timeout=5.0)
            
            # Use gather to send to all subscribers concurrently
            if len(analytics_subscribers[stream_id]) > 0:
                print(f"[Analytics Producer] Sending data to {len(analytics_subscribers[stream_id])} subscribers for {stream_id}")
            
            # Convert numpy types to Python native types for JSON serialization
            def convert_numpy_types(obj):
                import numpy as np
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {key: convert_numpy_types(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy_types(item) for item in obj]
                else:
                    return obj
            
            # Convert data to ensure JSON serialization compatibility
            serializable_data = convert_numpy_types(data)
            print(f"[Analytics Producer] Sending data to {len(analytics_subscribers[stream_id])} subscribers for {stream_id}")
            tasks = [subscriber.send_text(json.dumps(serializable_data)) for subscriber in analytics_subscribers[stream_id]]
            await asyncio.gather(*tasks, return_exceptions=False)
            
        except asyncio.TimeoutError:
            await asyncio.sleep(0.1)
        except Exception as e:
            print(f"[Analytics Producer] Error for {stream_id}: {e}. Exiting.")
            import traceback
            traceback.print_exc()
            break

    if stream_id in analytics_producer_tasks:
        del analytics_producer_tasks[stream_id]
    print(f"[Analytics Producer] Stopped for stream: {stream_id}")
    
    # Attempt to restart the producer if there are still subscribers
    if stream_id in analytics_subscribers and analytics_subscribers[stream_id]:
        print(f"[Analytics Producer] Restarting producer for {stream_id} due to remaining subscribers")
        await asyncio.sleep(2)  # Wait a bit before restarting
        if stream_id in analytics_subscribers and analytics_subscribers[stream_id]:
            task = asyncio.create_task(analytics_producer(stream_id))
            analytics_producer_tasks[stream_id] = task

@app.websocket("/ws/analytics/{stream_id}")
async def analytics_websocket(websocket: WebSocket, stream_id: str):
    await websocket.accept()
    
    if stream_id not in analytics_subscribers:
        analytics_subscribers[stream_id] = []
    analytics_subscribers[stream_id].append(websocket)
    print(f"[Analytics WebSocket] Client connected for {stream_id}. Total subscribers: {len(analytics_subscribers[stream_id])}")
    
    # Always start producer when client connects
    if stream_id not in analytics_producer_tasks:
        print(f"[Analytics WebSocket] Starting producer for {stream_id}")
        task = asyncio.create_task(analytics_producer(stream_id))
        analytics_producer_tasks[stream_id] = task
    else:
        print(f"[Analytics WebSocket] Producer already running for {stream_id}")

    try:
        while True:
            # Keep the connection alive by waiting for a message (or disconnect)
            await websocket.receive_text()
    except WebSocketDisconnect:
        print(f"[Analytics WebSocket] Client disconnected from {stream_id}.")
    finally:
        if stream_id in analytics_subscribers:
            analytics_subscribers[stream_id].remove(websocket)
            print(f"[Analytics WebSocket] Client removed for {stream_id}. Remaining subscribers: {len(analytics_subscribers[stream_id])}")
            if not analytics_subscribers[stream_id]:
                del analytics_subscribers[stream_id]
                print(f"[Analytics WebSocket] Last client for {stream_id} disconnected, cleaning up.")

# === Recording API Endpoints ===
@app.post("/api/recording/start")
async def start_recording(request: Request):
    """Start recording a stream"""
    try:
        data = await request.json()
        stream_id = data.get("stream_id")
        
        if not stream_id:
            return JSONResponse({"error": "Missing stream_id"}, status_code=400)
        
        # Generate unique record ID
        record_id = f"{stream_id}_{int(time.time())}"
        
        # In a real implementation, you would start recording the stream
        # For now, we'll just return success
        logger.info(f"Recording started for stream {stream_id} with ID {record_id}")
        
        return JSONResponse({
            "status": "success",
            "message": f"Recording started for stream {stream_id}",
            "record_id": record_id
        }, status_code=200)
        
    except Exception as e:
        logger.error(f"Error starting recording: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/api/recording/stop")
async def stop_recording(request: Request):
    """Stop recording a stream"""
    try:
        data = await request.json()
        stream_id = data.get("stream_id")
        record_id = data.get("record_id")
        
        if not stream_id or not record_id:
            return JSONResponse({"error": "Missing stream_id or record_id"}, status_code=400)
        
        # In a real implementation, you would stop recording and save the file
        # For now, we'll just return success
        logger.info(f"Recording stopped for stream {stream_id} with ID {record_id}")
        
        return JSONResponse({
            "status": "success",
            "message": f"Recording stopped for stream {stream_id}",
            "record_id": record_id
        }, status_code=200)
        
    except Exception as e:
        logger.error(f"Error stopping recording: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

# Initial load of ROIs when the application starts
@app.on_event("startup")
async def startup_event():
    global stream_rois
    try:
        if ROIS_JSON_PATH.exists():
            with open(str(ROIS_JSON_PATH), "r") as f:
                loaded_data = json.load(f)
                stream_rois = {
                    s_id: {
                        name: [(float(x), float(y)) for x, y in poly]
                        for name, poly in named_polys.items()
                    }
                    for s_id, named_polys in loaded_data.items()
                }
        else:
            with open(str(ROIS_JSON_PATH), "w") as f:
                f.write("{}")
            stream_rois = {}
    except Exception as e:
        stream_rois = {}
    asyncio.create_task(asyncio.to_thread(start_all))


if __name__ == "__main__":
    # Disable Uvicorn access logs
    logging.getLogger("uvicorn.access").disabled = True
    logging.getLogger("uvicorn.access").propagate = False
    
    # Suppress ultralytics noisy logs if they are not needed for production
    logging.getLogger("ultralytics").setLevel(logging.WARNING) 
    
    # Configure Uvicorn to run with access logs disabled
    config = uvicorn.Config(
        app, 
        host="0.0.0.0", 
        port=8013,
        log_config={
            "version": 1,
            "disable_existing_loggers": False,
            "loggers": {
                "uvicorn": {"level": "WARNING"},
                "uvicorn.error": {"level": "WARNING"},
                "uvicorn.access": {"handlers": [], "propagate": False}
            }
        }
    )
    server = uvicorn.Server(config)
    server.run()
    # nvidia-smi

# sudo kill -9 1001750 1001751   kill all processes

# gunicorn src.main:app -c src/gunicorn_conf.py

#  ps -ef | grep '/boxmot/.env/bin/python3' | grep -v grep | awk '{print $2}' | xargs -r kill -9
# pm2 start main.py --interpreter=python3 --name=boxmot-server
# source .venv/bin/activate
# conda activate
# pm2 start train.py --name "ocr-training"