import threading, uvicorn, asyncio, queue
import os, sys
from fastapi import FastAPI, WebSocket ,Request
from fastapi.responses import HTMLResponse , JSONResponse
from pathlib import Path
import json
import logging
from config import get_camera_sources
from rstp import ffmpeg_reader
from collecter import rtsp_batch_collector, global_batch_collector,global_batch_collector
from tracker import run_yolo_batch, trackers, stop_all_trackers, clear_broadcast_queues
from boxmot.tracker_zoo import create_tracker, get_tracker_config
import tracker
import torch




app = FastAPI()
broadcast_queues = {"default": queue.Queue(maxsize=100)}
MODEL_AND_TRACKER_SELECTION=Path("/home/quadro/boxmot/model_and_tracker_selection.json")
ROIS_JSON_PATH = Path("/home/quadro/boxmot/rois.json")
stream_rois = {}

# Helper to get/set model/tracker
import psutil

def memory_monitor(threshold_percent=85, check_interval=10):
    """
    Monitor system memory and restart pipeline if usage exceeds threshold.
    """
    while True:
        try:
            mem = psutil.virtual_memory()
            if mem.percent >= threshold_percent:
                print(f"[RAM MONITOR] Memory usage high: {mem.percent}%. Restarting pipeline...")
                restart_all()  # or call restart_pm2() if preferred
                time.sleep(15)  # Cooldown after restart
            else:
                time.sleep(check_interval)
        except Exception as e:
            print(f"[RAM MONITOR] Error: {e}")
            time.sleep(check_interval)





def get_setting(key, default=None):
    if MODEL_AND_TRACKER_SELECTION.exists():
        try:
            data = json.loads(MODEL_AND_TRACKER_SELECTION.read_text())
            return data.get(key, default)
        except Exception:
            return default
    return default

def set_setting(key, value):
    data = {}
    if MODEL_AND_TRACKER_SELECTION.exists():
        try:
            data = json.loads(MODEL_AND_TRACKER_SELECTION.read_text())
        except Exception:
            data = {}
    data[key] = value
    MODEL_AND_TRACKER_SELECTION.write_text(json.dumps(data, indent=2))

@app.post("/set_model")
async def set_model(request: Request):
    data = await request.json()
    model = data.get("model")
    if not model:
        return JSONResponse({"error": "Missing model"}, status_code=400)
    set_setting("model", model)
    start_all()  # Apply new model immediately
    stop_all()   # Then stop previous processes
    return {"status": "ok", "model": model}

@app.post("/set_tracker")
async def set_tracker(request: Request):
    data = await request.json()
    tracker = data.get("tracker")
    if not tracker:
        return JSONResponse({"error": "Missing tracker"}, status_code=400)
    set_setting("tracker", tracker)
    start_all()  # Apply new tracker immediately
    stop_all()   # Then stop previous processes
    return {"status": "ok", "tracker": tracker}




@app.post("/save_settings")
async def save_settings(request: Request):
    data = await request.json()
    if not data.get("name") or not data.get("value"):
        return JSONResponse({"error": "Missing name or value"}, status_code=400)

    existing = {}
    if MODEL_AND_TRACKER_SELECTION.exists():
        existing = json.loads(MODEL_AND_TRACKER_SELECTION.read_text())

    existing[data["name"]] = data["value"]
    MODEL_AND_TRACKER_SELECTION.write_text(json.dumps(existing, indent=2))

    # Send response first
    response = {"status": "ok"}

    def restart_pm2():
        import subprocess, time
        time.sleep(1)  # Give the response time to go out
        try:
            subprocess.run(["pm2", "restart", "boxmot-server"], check=True)
        except Exception as e:
            print(f"[ERROR] pm2 restart failed: {e}")
    import threading
    threading.Thread(target=restart_pm2, daemon=True).start()
    return response

# === Web UI ===
@app.post("/save_rois")
async def save_rois(request: Request):
    """Accept and update ROI polygons for each stream."""
    data = await request.json()
    # Validate and update the global stream_rois in tracker
    if not isinstance(data, dict):
        return JSONResponse({"error": "Invalid format"}, status_code=400)
    # Each value should be a list of polygons, each polygon a list of [x, y] points
    for stream_id, polygons in data.items():
        if not isinstance(polygons, list):
            return JSONResponse({"error": f"Invalid polygons for stream {stream_id}"}, status_code=400)
        for poly in polygons:
            if not (isinstance(poly, list) and all(isinstance(pt, list) and len(pt) == 2 for pt in poly)):
                return JSONResponse({"error": f"Invalid polygon format for stream {stream_id}"}, status_code=400)
    # Update only the relevant streams, don't clear all
    for stream_id, polygons in data.items():
        stream_rois[stream_id] = [ [tuple(pt) for pt in poly] for poly in polygons ]
    # Save to disk, handle errors
    try:
        with open(str(ROIS_JSON_PATH), "w") as f:
            json.dump({k: [ [list(pt) for pt in poly] for poly in v] for k,v in stream_rois.items()}, f)
        print("[ROI] Updated stream_rois and saved to rois.json:", dict(stream_rois))
        return {"status": "rois updated", "num_streams": len(data), "rois": dict(src.tracker.stream_rois)}
    except Exception as e:
        print(f"[ROI] Failed to write {ROIS_JSON_PATH}: {e}")
        # Try to create a blank file if missing/corrupt
        try:
            with open(str(ROIS_JSON_PATH), "w") as f:
                f.write("{}")
        except Exception as e2:
            print(f"[ROI] Also failed to create blank {ROIS_JSON_PATH}: {e2}")
        return JSONResponse({"error": f"Failed to save ROIs: {e}"}, status_code=500)


@app.get("/load_rois")
async def load_rois():
    """Return current ROI polygons for all streams as JSON."""
    try:
        with open(str(ROIS_JSON_PATH), "r") as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"[ROI] Failed to load {ROIS_JSON_PATH}: {e}")
        # Try to create a blank file if missing/corrupt
        try:
            with open(str(ROIS_JSON_PATH), "w") as f:
                f.write("{}")
        except Exception as e2:
            print(f"[ROI] Also failed to create blank {ROIS_JSON_PATH}: {e2}")
        return {}  # Return empty if not found or error

@app.get("/")
async def index():
    html = Path("/home/quadro/boxmot/web/index.html").read_text()
    return HTMLResponse(html)

@app.get("/streams")
async def get_active_streams():

    """"Endpoint to get a list of active camera streams."""

    return list(get_camera_sources().keys())

@app.websocket("/ws")
async def video_websocket(websocket: WebSocket):

    """"
    WebSocket endpoint to stream video frames to the client.
    This endpoint accepts WebSocket connections and streams video frames"""
    
    await websocket.accept()
    print("[WebSocket] Client connected")

    q = broadcast_queues["default"]
    while True:
        try:
            msg = q.get(timeout=5)
            # print("[WebSocket] Sending frame")
            await websocket.send_text(msg)
        except queue.Empty:
            await asyncio.sleep(0.05)
        except Exception as e:
            print("[WebSocket ERROR]:", e)
            break

def safe_thread(target, *args):
    """
    Start a thread with exception handling.
    This function wraps the target function in a try-except block to log any exceptions that occur."""
    def wrapper():
        try:
            target(*args)
        except Exception as e:
            logging.exception(f"[THREAD CRASHED] {target.__name__}: {e}")
    t = threading.Thread(target=wrapper, daemon=True)
    t.start()



def start_all():
    """
    Start all necessary threads for the application.
    """
    safe_thread(rtsp_batch_collector)
    safe_thread(global_batch_collector)  # <-- Fill global_frame_queue for YOLO batch
    safe_thread(memory_monitor, 85)  # Start RAM monitor with 85% threshold

    cam_sources = get_camera_sources()
    for stream_id, rtsp_url in cam_sources.items():
        safe_thread(ffmpeg_reader, rtsp_url, stream_id)
        # Trackers will be created on demand in run_yolo_batch
    # Start only one global YOLO batch thread
    safe_thread(run_yolo_batch, broadcast_queues)

def stop_all():
    """
    Stop all threads and clear state for the pipeline.
    """
    stop_all_trackers()
    clear_broadcast_queues(broadcast_queues)
    # Optionally, clear other global state, queues, etc.

def restart_all():
    stop_all()
    start_all()

@app.post("/restart_pipeline")
async def restart_pipeline():
    restart_all()
    return {"status": "pipeline restarted"}

start_all()
if __name__ == "__main__":
    
    import logging
    logging.getLogger("uvicorn.access").disabled = True
    logging.getLogger("ultralytics").setLevel(logging.WARNING)


    
    uvicorn.run(app, host="0.0.0.0", port=8012, log_level="info")


# nvidia-smi

# sudo kill -9 1001750 1001751   kill all processes

# gunicorn src.main:app -c src/gunicorn_conf.py

#  ps -ef | grep '/boxmot/.env/bin/python3' | grep -v grep | awk '{print $2}' | xargs -r kill -9
# pm2 start main.py --interpreter=python3 --name=boxmot-server
