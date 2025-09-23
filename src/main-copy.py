import threading, uvicorn, asyncio, queue
import os, sys
from fastapi import FastAPI, Request
from fastapi.websockets import WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import json
import logging
import glob
from config import get_camera_sources # Assuming this is a fast, non-blocking function
from rstp import ffmpeg_reader, stop_flag
from collecter import global_batch_collector, frame_processor, frame_queues
from tracker import run_yolo_batch, trackers, stop_all_trackers, clear_broadcast_queues
from boxmot.tracker_zoo import create_tracker, get_tracker_config
import tracker
import torch
import time
import psutil

# Configure logger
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
CAPTURES_DIR = BASE_DIR / "src" / "captures"

# Ensure captures directory exists
CAPTURES_DIR.mkdir(parents=True, exist_ok=True)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

# Mount captures directory for image serving
app.mount("/captures", StaticFiles(directory=str(CAPTURES_DIR)), name="captures")

# Global queue for frame processing
from rstp import shared_queue

# Global event to signal threads to stop
stop_flag = stop_flag or threading.Event()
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
        if not stream_url.startswith(('rtsp://', 'http://', 'https://', 'rtmp://')):
            return JSONResponse({"error": "Invalid stream URL. Must start with rtsp://, http://, https://, or rtmp://"}, status_code=400)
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
async def get_active_streams():
    """"Endpoint to get a list of active camera streams."""
    # This function should be fast and not involve heavy I/O or network calls.
    # If get_camera_sources is slow, it needs to be optimized or cached.
    try:
        sources = get_camera_sources()
        return JSONResponse(list(sources.keys()), status_code=200)
    except Exception as e:
        return JSONResponse({"error": f"Failed to get active streams: {str(e)}"}, status_code=500)

@app.websocket("/ws")
async def video_websocket(websocket: WebSocket):
    """"
    WebSocket endpoint to stream video frames to the client.
    This endpoint accepts WebSocket connections and streams video frames"""

    await websocket.accept()
    logger.info("[WebSocket] Client connected")

    q = broadcast_queues["default"]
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
                print(f"[WEBSOCKET_DEBUG] Queue size: {q.qsize()}")
                print(f"[WEBSOCKET_DEBUG] Messages sent: {websocket_stats['messages_sent']}")
                print(f"[WEBSOCKET_DEBUG] Queue empty events: {websocket_stats['queue_empty_count']}")
                print(f"[WEBSOCKET_DEBUG] Send errors: {websocket_stats['send_errors']}")
                if websocket_stats['messages_sent'] > 0:
                    avg_wait_time = websocket_stats['total_wait_time'] / websocket_stats['messages_sent']
                    avg_send_time = websocket_stats['total_send_time'] / websocket_stats['messages_sent']
                    print(f"[WEBSOCKET_DEBUG] Avg wait time: {avg_wait_time:.4f}s, Avg send time: {avg_send_time:.4f}s")
                websocket_stats['last_debug_time'] = cycle_start_time
            
            # Queue get timing
            queue_start_time = time.time()
            # CORRECTED: Use asyncio.to_thread for synchronous queue.Queue.get()
            # This ensures the blocking call runs in a separate thread, not blocking the event loop.
            msg = await asyncio.to_thread(q.get, timeout=5)
            queue_wait_time = time.time() - queue_start_time
            websocket_stats['total_wait_time'] += queue_wait_time
            
            print(f"[WEBSOCKET_DEBUG] Got message from queue in {queue_wait_time:.4f}s, Queue size after get: {q.qsize()}")
            
            # WebSocket send timing
            send_start_time = time.time()
            await websocket.send_text(msg)
            send_time = time.time() - send_start_time
            websocket_stats['total_send_time'] += send_time
            websocket_stats['messages_sent'] += 1
            
            total_cycle_time = time.time() - cycle_start_time
            print(f"[WEBSOCKET_DEBUG] Sent message in {send_time:.4f}s, Total cycle: {total_cycle_time:.4f}s, Message length: {len(msg)}")
            
        except queue.Empty: # This specific exception is raised by q.get(timeout=X)
            websocket_stats['queue_empty_count'] += 1
            print(f"[WEBSOCKET_DEBUG] Queue empty (count: {websocket_stats['queue_empty_count']}), waiting...")
            # logger.debug("[WebSocket] Queue empty, waiting...") # Too noisy for INFO level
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



def start_all():
    num_frame_processors = 4
    frame_proc_threads = []
    for i in range(num_frame_processors):
        thread = threading.Thread(
            target=frame_processor,
            args=(shared_queue, stop_flag),
            daemon=True,
            name=f"FrameProcessorThread-{i}"
        )
        thread.start()
        frame_proc_threads.append(thread)
    collector_thread = threading.Thread(
        target=global_batch_collector,
        daemon=True,
        name="BatchCollectorThread"
    )
    collector_thread.start()
    yolo_thread = threading.Thread(
        target=run_yolo_batch,
        args=(broadcast_queues,),
        daemon=True,
        name="YOLOBatchThread"
    )
    yolo_thread.start()
    try:
        cam_sources = get_camera_sources()
        for stream_id, rtsp_url in cam_sources.items():
            thread = threading.Thread(
                target=ffmpeg_reader,
                args=(rtsp_url, stream_id),
                daemon=True,
                name=f"FFmpegReader-{stream_id}"
            )
            thread.start()
            time.sleep(0.2)
    except Exception as e:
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
    """Get list of available stream folders with image counts"""
    try:
        base_dir = Path(__file__).resolve().parent.parent
        captures_dir = base_dir / "src" / "captures"
        if not captures_dir.exists():
            return {"streams": []}
        
        streams = []
        for stream_folder in captures_dir.iterdir():
            if stream_folder.is_dir() and stream_folder.name.startswith("stream_"):
                stream_id = stream_folder.name.replace("stream_", "")
                image_files = list(stream_folder.glob("*.jpg"))
                streams.append({
                    "stream_id": stream_id,
                    "image_count": len(image_files),
                    "folder_name": stream_folder.name
                })
        
        return {"streams": streams}
    except Exception as e:
        logger.error(f"Error getting gallery streams: {e}")
        return {"streams": [], "error": str(e)}

@app.get("/api/gallery/images/{stream_id}")
def get_stream_images(stream_id: str, page: int = 1, limit: int = 50):
    """Get paginated images for a specific stream"""
    try:
        base_dir = Path(__file__).resolve().parent.parent
        stream_folder = base_dir / "src" / "captures" / f"stream_{stream_id}"
        if not stream_folder.exists():
            return {"images": [], "total": 0, "page": page, "limit": limit}
        
        # Get all image files sorted by modification time (newest first)
        image_files = sorted(
            stream_folder.glob("*.jpg"),
            key=lambda x: x.stat().st_mtime,
            reverse=True
        )
        
        total = len(image_files)
        start_idx = (page - 1) * limit
        end_idx = start_idx + limit
        page_files = image_files[start_idx:end_idx]
        
        images = []
        for img_file in page_files:
            # Extract info from filename: YYYYMMDD-HHMMSS-trackid-roi-duration.jpg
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
                # Check if there's a duration part (ends with 's')
                if len(parts) >= 5 and parts[4].endswith('s'):
                    duration = parts[4]  # Keep the 's' suffix for display
                elif len(parts) == 4:
                    # Old format without duration
                    duration = "N/A"
            
            images.append({
                "filename": filename,
                "path": f"/captures/stream_{stream_id}/{filename}",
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
def gallery_page():
    """Serve the image gallery page"""
    # Use BASE_DIR to construct absolute path
    base_dir = Path(__file__).resolve().parent.parent
    gallery_html = base_dir / "src" / "web" / "gallery.html"
    if gallery_html.exists():
        return HTMLResponse(content=gallery_html.read_text(), status_code=200)
    else:
        return HTMLResponse(content="<h1>Gallery page not found</h1>", status_code=404)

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
    logging.getLogger("uvicorn.access").disabled = True
    # Suppress ultralytics noisy logs if they are not needed for production
    logging.getLogger("ultralytics").setLevel(logging.WARNING) 
    uvicorn.run(app, host="0.0.0.0", port=8012, log_level="info")

# nvidia-smi

# sudo kill -9 1001750 1001751   kill all processes

# gunicorn src.main:app -c src/gunicorn_conf.py

#  ps -ef | grep '/boxmot/.env/bin/python3' | grep -v grep | awk '{print $2}' | xargs -r kill -9
# pm2 start main.py --interpreter=python3 --name=boxmot-server
# source .venv/bin/activate
# conda activate
# pm2 start train.py --name "ocr-training" --no-autorestart