import os
import time
import cv2
import numpy as np
import threading
import subprocess
import queue
import traceback
from datetime import datetime
from ultralytics import YOLO # Assuming YOLO is installed and available
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

# --- Global variables ---
# Output directories for saving crops
OUTPUT_DIR = "/mnt/additional-disk/boxmot/src2/outputs"
# Define a specific subdirectory for person crops within OUTPUT_DIR
PERSON_CROPS_DIR = os.path.join(OUTPUT_DIR, "persons")

# Create output directories (ensure they exist before the app starts)
os.makedirs(PERSON_CROPS_DIR, exist_ok=True) # Ensure the 'persons' subdirectory exists

# Templates directory
TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# Model path
PLATE_MODEL_PATH = "/mnt/additional-disk/boxmot/weights/yolov8n-face-lindevs.pt" # Path to your YOLOv8 person detection model

# === GLOBAL STATE FOR VIDEO PROCESSING ===
vehicle_count = 0
frame_count = 0
frame_lock = threading.Lock() # Lock for display_image
display_image = None # Image to be displayed in the web stream

# Models will be loaded here
plate_model = None
last_saved_time = {}
COOLDOWN_PERIOD = 5  # Cooldown period in seconds for saving crops

# Global frame queue with a maximum size to prevent memory issues
frame_queue = queue.Queue(maxsize=200)  # Increased queue size slightly
processing_active = True # Control flag for threads

MAX_RTSP_RETRIES = 1000
RTSP_RETRY_DELAY_SEC = 5

# --- Helper Functions ---
def add_padding(x1, y1, x2, y2, img_shape, padding_ratio=0.05):
    """Adds padding to a bounding box, ensuring it stays within image bounds."""
    h, w = img_shape[:2]
    pad_x = int((x2 - x1) * padding_ratio)
    pad_y = int((y2 - y1) * padding_ratio)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)
    return x1, y1, x2, y2
def process_video2(frame):
    """Processes a single video frame for person detection and tracking."""
    global frame_count, display_image, plate_model, last_saved_time

    frame_count += 1
    t0 = time.time()
    annotated = frame.copy() # Start with a fresh copy for annotations

    try:
        if plate_model is None:
            with frame_lock: # Protect access to display_image
                display_image = annotated.copy()
                cv2.putText(display_image, "Model not loaded yet...", (50, 50),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return

        # Run detection with person-only filter + tracking using ByteTrack
        results = plate_model.track(
            frame,
            device="cuda:0",
            verbose=False,
            conf=0.40,
            classes=[0],  # class 0 = person in COCO
            tracker="bytetrack.yaml"
        )[0]

        for box in results.boxes:
            if not hasattr(box, 'id') or box.id is None:
                continue

            track_id = int(box.id.item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, y1, x2, y2 = add_padding(x1, y1, x2, y2, frame.shape)

            # Draw rectangle and track ID
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, f"ID: {track_id}", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            now = time.time()
            last_time = last_saved_time.get(track_id, 0)

            if now - last_time >= COOLDOWN_PERIOD:
                crop = frame[y1:y2, x1:x2]
                timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{timestamp_str}.jpg" # Filename is just timestamp now

                # --- NEW LOGIC: Create track_id specific subdirectory ---
                track_id_dir = os.path.join(PERSON_CROPS_DIR, str(track_id))
                os.makedirs(track_id_dir, exist_ok=True) # Ensure the subdirectory exists

                save_path = os.path.join(track_id_dir, filename) # Save within the track_id folder
                # --- END NEW LOGIC ---

                try:
                    if cv2.imwrite(save_path, crop):
                        print(f"[SAVED] Person {track_id} -> {save_path}")
                        last_saved_time[track_id] = now  # update cooldown only on successful save
                    else:
                        print(f"[ERROR] Failed to save image to {save_path} (imwrite returned False)")
                except Exception as e:
                    print(f"[ERROR] Exception while saving crop to {save_path}: {e}")
                    traceback.print_exc()
            else:
                pass # Do nothing if cooldown is active

        # FPS display for processing
        elapsed = time.time() - t0
        fps = 1.0 / elapsed if elapsed > 0 else 0
        cv2.putText(annotated, f"Processing FPS: {fps:.2f}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # Display queue size on the frame for debugging
        # cv2.putText(annotated, f"Queue: {frame_queue.qsize()}/{frame_queue.maxsize}", (10, 60),
        #                         cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Update display_image within the lock
        with frame_lock:
            display_image = annotated # Assign the fully annotated frame

    except Exception as e:
        print(f"[ERROR] Error in process_video2: {e}")
        traceback.print_exc()

def frame_processor():
    """Worker thread function to process frames from the queue"""
    print("[INFO] Frame processing thread started.")
    while processing_active or not frame_queue.empty():
        try:
            image = frame_queue.get(timeout=0.2)
            if image is None:
                print("[INFO] Frame processing thread received stop signal.")
                break
            try:
                process_video2(image)
            except Exception as e:
                print(f"[ERROR] Error in frame processing: {e}")
            finally:
                frame_queue.task_done()
        except queue.Empty:
            continue
    print("[INFO] Frame processing thread stopped.")

def rtsp_frame_generator(rtsp_url, width=640, height=640):
    """
    Captures frames from an RTSP or HLS (.m3u8) stream using FFmpeg and puts them into a queue.
    """
    global processing_active
    print("[INFO] Starting RTSP/HLS frame generator...")

    # Start frame processing thread if not already running
    if not any(t.name == "frame_processor_thread" for t in threading.enumerate()):
        processing_thread = threading.Thread(target=frame_processor, daemon=True, name="frame_processor_thread")
        processing_thread.start()
        print("[INFO] Spun up frame_processor_thread.")
    else:
        print("[INFO] frame_processor_thread is already running.")

    # Build FFmpeg command based on URL type
    if rtsp_url.endswith(".m3u8") or rtsp_url.startswith("http"):
        ffmpeg_cmd = [
            "ffmpeg",
            "-loglevel", "error",
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "-i", rtsp_url,
            "-f", "image2pipe",
            "-pix_fmt", "bgr24",
            "-vcodec", "rawvideo",
            '-vf', f'scale=in_range=full:out_range=full,scale={width}:{height}',
            "-an", "-sn",
            "-"
        ]
    else:
        ffmpeg_cmd = [
            "ffmpeg",
            "-loglevel", "error",
            "-rtsp_transport", "tcp",
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "-i", rtsp_url,
            "-f", "image2pipe",
            "-pix_fmt", "bgr24",
            "-vcodec", "rawvideo",
            '-vf', f'scale=in_range=full:out_range=full,scale={width}:{height}',
            "-an", "-sn",
            "-"
        ]

    retries = 0
    frame_rate_capture_count = 0 # Renamed for clarity to distinguish from display FPS
    last_log_time = time.time()

    while retries < MAX_RTSP_RETRIES and processing_active:
        pipe = None
        try:
            print(f"[INFO] Attempting to start FFmpeg process (Retry {retries + 1}/{MAX_RTSP_RETRIES})...")
            pipe = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE, bufsize=10**8, stderr=subprocess.PIPE)

            frame_rate_capture_count = 0
            last_log_time = time.time()
            frame_size = width * height * 3

            while processing_active:
                if pipe.poll() is not None:
                    print("[WARN] FFmpeg process ended unexpectedly.")
                    stderr_output = pipe.stderr.read().decode('utf-8', errors='ignore')
                    if stderr_output:
                        print(f"[FFMPEG ERROR] {stderr_output}")
                    break

                raw_image = pipe.stdout.read(frame_size)

                if not raw_image:
                    print("[WARN] No frame data received from FFmpeg. Stream might have ended or is slow.")
                    break

                if len(raw_image) != frame_size:
                    print(f"[WARN] Incomplete frame received ({len(raw_image)}/{frame_size} bytes). Dropping.")
                    continue

                try:
                    image = np.frombuffer(raw_image, dtype='uint8').reshape((height, width, 3))
                    try:
                        # Put frames into the queue. Small timeout to avoid blocking capture thread indefinitely.
                        frame_queue.put(image, timeout=0.5) 
                        frame_rate_capture_count += 1
                        current_time = time.time()
                        if current_time - last_log_time >= 5.0:
                            fps = frame_rate_capture_count / (current_time - last_log_time)
                            print(f"[STATUS] RTSP Capture FPS: {fps:.1f} | Queue size: {frame_queue.qsize()}")
                            last_log_time = current_time
                            frame_rate_capture_count = 0
                    except queue.Full:
                        print("[WARN] Frame queue full, dropping frame from capture...")
                except Exception as e:
                    print(f"[ERROR] Error converting raw image to numpy array: {e}")
                    continue

        except Exception as e:
            print(f"[ERROR] RTSP stream processing failed: {e}. Retrying in {RTSP_RETRY_DELAY_SEC} seconds...")
        finally:
            if pipe and pipe.poll() is None:
                print("[INFO] Terminating FFmpeg process...")
                pipe.terminate()
                try:
                    pipe.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    print("[WARN] FFmpeg did not exit in time, forcing kill.")
                    pipe.kill()
                    pipe.wait()

            retries += 1
            if processing_active:
                time.sleep(RTSP_RETRY_DELAY_SEC)

    print(f"[ERROR] RTSP stream terminated after {MAX_RTSP_RETRIES} retries. Could not establish a stable connection.")


def generate_stream():
    """Generates the MJPEG stream for the web page."""
    last_frame_time = time.time()
    frame_count_for_fps = 0
    display_fps = 0

    try:
        while True:
            start_time = time.time()
            current_display_image = None
            
            # Acquire lock to read display_image
            with frame_lock:
                if display_image is not None:
                    current_display_image = display_image.copy() # Make a copy to avoid modification during encoding

            if current_display_image is None:
                frame = np.zeros((640, 640, 3), dtype=np.uint8)
                cv2.putText(frame, "Waiting for video stream...", (50, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            else:
                frame = current_display_image # Use the copied frame

            # Calculate display FPS for the stream itself
            frame_count_for_fps += 1
            if time.time() - last_frame_time >= 1.0:
                display_fps = frame_count_for_fps / (time.time() - last_frame_time)
                frame_count_for_fps = 0
                last_frame_time = time.time()

            # Add display FPS to the frame (if it's not already covered by processing FPS)
            # if display_fps > 0:
            #     cv2.putText(frame, f"Display FPS: {display_fps:.1f}", (10, 90), # Adjusted Y position
            #                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Encode the frame to JPEG
            success, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not success:
                continue
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n'
                   b'\r\n' + frame_bytes + b'\r\n')

            elapsed = time.time() - start_time
            # Try to maintain a target FPS for the web stream (e.g., 20 FPS = 0.05 sec/frame)
            time_to_wait = max(0, 0.05 - elapsed) # Target ~20 FPS for web display
            time.sleep(time_to_wait)

    except GeneratorExit:
        print("[INFO] Client closed stream connection.")
    except Exception as e:
        print(f"[ERROR] Stream generation failed: {e}")
        
def get_capture_data():
    """Retrieves metadata for captured person images, now organized by track_id."""
    captures = []
    base_directory = PERSON_CROPS_DIR

    if not os.path.exists(base_directory):
        return []

    all_files_with_meta = [] # To store (filepath, mod_time, track_id) tuples

    # Walk through track_id subdirectories
    for track_id_dir_name in os.listdir(base_directory):
        track_id_dir_path = os.path.join(base_directory, track_id_dir_name)

        if os.path.isdir(track_id_dir_path):
            # Attempt to convert dir name to int track_id, skip if not a valid ID
            try:
                track_id = int(track_id_dir_name)
            except ValueError:
                continue # Skip directories that are not valid track IDs

            for filename in os.listdir(track_id_dir_path):
                if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    filepath = os.path.join(track_id_dir_path, filename)
                    all_files_with_meta.append((filepath, os.path.getmtime(filepath), track_id))

    # Sort all files globally by modification time (most recent first)
    all_files_with_meta.sort(key=lambda x: x[1], reverse=True)

    for filepath, mod_time, track_id in all_files_with_meta:
        filename = os.path.basename(filepath)
        timestamp_display = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mod_time))

        captures.append({
            "track_id": track_id,
            "timestamp": timestamp_display,
            # IMPORTANT: The 'path' here needs to reflect the new nested structure
            # Example: /captured_persons/1/20240723_103045.jpg
            "path": f"/captured_persons/{track_id}/{filename}"
        })
        # if len(captures) >= 1000: # Limit to latest 30 captures
        #     break

    return captures

# --- FastAPI Lifespan Event Handler ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handles application startup and shutdown events using lifespan.
    """
    global plate_model, display_image, processing_active

    print("[INFO] Application startup initiated (Lifespan).")

    initial_height, initial_width = 640, 640 # Use a consistent resolution

    # === Startup Logic ===
    # FIX: Add frame_lock here!
    with frame_lock:
        display_image = np.zeros((initial_height, initial_width, 3), dtype=np.uint8)
        cv2.putText(display_image, "Loading models...", (50, initial_height // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
    # Load plate detection model and start RTSP in a separate thread
    def load_models_and_start_rtsp_thread_func():
        global plate_model, display_image, processing_active
        try:
            plate_model = YOLO(PLATE_MODEL_PATH)
            print(f"[INFO] Person detection model loaded from: {PLATE_MODEL_PATH}")

            with frame_lock: # Protect access to display_image
                display_image = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(display_image, "Models loaded. Starting video...", (30, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            #rtsp_url="http://nvr.tools.thefusionapps.com/vod/emer-entry/start/1752838200/end/1752841800/master.m3u8"
            rtsp_url = "rtmp://192.168.0.216:1936/my_camera" # Your RTSP URL
            print("[INFO] Starting RTSP frame generator thread...")
            # Ensure processing_active is True when starting
            processing_active = True
            rtsp_thread = threading.Thread(
                target=rtsp_frame_generator,
                args=(rtsp_url, 640, 640),
                daemon=True,
                name="rtsp_generator_thread"
            )
            rtsp_thread.start()
            print(f"[INFO] RTSP generator thread started: {rtsp_thread.name}")

        except Exception as e:
            error_msg = f"Error loading models or starting RTSP: {str(e)}"
            print(f"[ERROR] {error_msg}")
            traceback.print_exc()
            with frame_lock: # Protect access to display_image
                display_image = np.zeros((640, 640, 3), dtype=np.uint8)
                cv2.putText(display_image, error_msg, (30, 220),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(display_image, "Check server logs for details.", (30, 260),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    model_loading_thread = threading.Thread(target=load_models_and_start_rtsp_thread_func, daemon=True, name="model_loading_and_rtsp_thread")
    model_loading_thread.start()
    print("[INFO] Model loading and RTSP thread initiated.")

    yield # This is where your application starts running

    # === Shutdown Logic ===
    print("[INFO] Application shutdown initiated (Lifespan).")
    processing_active = False # Signal all processing loops to stop

    # Put a sentinel value for the frame processor thread to exit gracefully
    if not frame_queue.full(): # Only put if not full to avoid blocking shutdown
        frame_queue.put(None)

    # Give some time for threads to gracefully shut down
    # Iterate through all threads and attempt to join the ones you started
    for t in threading.enumerate():
        if t.name in ["frame_processor_thread", "rtsp_generator_thread", "model_loading_and_rtsp_thread"] and t.is_alive():
            print(f"[INFO] Waiting for thread '{t.name}' to terminate...")
            t.join(timeout=10.0) # Give it some time to process remaining frames
            if t.is_alive():
                print(f"[WARN] Thread '{t.name}' did not terminate gracefully.")
            else:
                print(f"[INFO] Thread '{t.name}' terminated.")

    print("[INFO] Application shutdown complete.")


# --- FastAPI App Initialization ---
app = FastAPI(lifespan=lifespan) # Pass the lifespan context manager here

# Mount the specific directory for person crops, accessible via /captured_persons
app.mount("/captured_persons", StaticFiles(directory=PERSON_CROPS_DIR), name="captured_persons")


# --- FastAPI Endpoints (remain unchanged) ---
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        generate_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0"
        }
    )

@app.get("/plates") # Keeping this name for now, but consider renaming to /persons
def captures():
    return JSONResponse(content=get_capture_data())

if __name__ == "__main__":
    import uvicorn
    import subprocess

    # Check if FFmpeg is installed
    try:
        subprocess.run(["ffmpeg", "-version"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        print("[ERROR] FFmpeg is not found. Please install FFmpeg and ensure it's in your system's PATH.")
        exit(1)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] FFmpeg check failed: {e}")
        exit(1)

    print("[INFO] Starting FastAPI application...")
    # Use reload=False in production for better stability, true for development
    uvicorn.run("person_deduction:app", host="0.0.0.0", port=8002, reload=True) # Changed "person_deduction:app" to "main:app" assuming your file is named main.py
