import cv2
import numpy as np
import os
import re
import time
import threading
from collections import deque # For plate_memory, if tracking is added later
import subprocess
from fastapi import FastAPI, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from ultralytics import YOLO
# from cv2.dnn_superres import DnnSuperResImpl_create
from sklearn.cluster import DBSCAN
import easyocr # Import easyocr
# --- FastAPI App Initialization ---
app = FastAPI()

# === CONFIGURATION ===
# Paths to your trained models
# PLATE_MODEL_PATH = "/home/quadro/boxmot/weights/tr8n.engine"
PLATE_MODEL_PATH="weights/license-plate-finetune-v1m.pt" # Path to your YOLOv8 plate detection model
OCR_MODEL_PATH = "/home/quadro/boxmot/src2/ocr_plate_train5/ocr_char_model5/weights/best.pt"
SUPERRES_MODEL_PATH = "/home/quadro/boxmot/weights/EDSR_x2.pb" # Path to your EDSR model

# Optimal enhancement parameters (determine these empirically from prior grid search)
OPTIMAL_CLAHE_CLIP = 3.0
OPTIMAL_SIGMA = 2.0

# OCR Model's expected input image size (e.g., 640x640)
OCR_TARGET_IMG_SIZE = 640

# Post-processing thresholds (normalized to OCR_TARGET_IMG_SIZE)
# Adjust these based on visual inspection of character spacing
MAX_VERTICAL_DIST_THRESHOLD_NORMALIZED = 0.03 # Max 3% of image height for same line
DBSCAN_EPS_NORMALIZED = 0.025 # Max 2.5% of image height for DBSCAN clustering (for 2-line plates)

# Output directories for saving crops (optional, can be disabled for pure streaming)
OUTPUT_DIR = "src2/output"
PLATE_CROPS_DIR = os.path.join(OUTPUT_DIR, "plates")
VEHICLE_CROPS_DIR = os.path.join(OUTPUT_DIR, "vehicles")

# Create output directories
os.makedirs(PLATE_CROPS_DIR, exist_ok=True)
os.makedirs(VEHICLE_CROPS_DIR, exist_ok=True)

# === GLOBAL MODELS (Loaded Once at Startup) ===
plate_model = None
ocr_model = None
easyocr_reader = None # EasyOCR Reader instance

superres_model = None

# === GLOBAL STATE FOR VIDEO PROCESSING ===
vehicle_count = 0
frame_count = 0
frame_lock = threading.Lock()
display_image = None # Image to be displayed in the web stream

# === HELPER FUNCTIONS ===

# --- Optional Format Validator for Indian plates ---
def validate_and_reorder(text):
    """
    Attempts to reformat the OCR result into a standard Indian plate format.
    Adjust regex patterns to cover all expected Indian plate variations.
    """
    # Remove any non-alphanumeric characters
    text = re.sub(r"[^A-Z0-9]", "", text).upper() # Ensure uppercase for consistency

    # Common Indian plate formats (examples, expand as needed)
    # Format 1: StateCode(2) RTO(2) Series(1-2) Number(4) e.g., TN01 AB1234, TN01 A1234
    pattern1 = re.compile(r"([A-Z]{2})(\d{2})([A-Z]{1,2})(\d{4})")
    match1 = pattern1.match(text)
    if match1:
        return f"{match1.group(1)}{match1.group(2)} {match1.group(3)}{match1.group(4)}"
    
    # Format 2: StateCode(2) RTO(2) Number(4) (older format or specific vehicles)
    pattern2 = re.compile(r"([A-Z]{2})(\d{2})(\d{4})")
    match2 = pattern2.match(text)
    if match2:
        return f"{match2.group(1)}{match2.group(2)} {match2.group(3)}"

    # Add more patterns if necessary for other variations (e.g., 5-digit numbers, etc.)
    
    return text # Fallback if no pattern matches

def enhance_plate_image(img, clahe_clip, sigma):
    """
    Applies denoising, CLAHE for contrast, and sharpening to an image.
    Returns a BGR (3-channel) enhanced image.
    """
    # Ensure image is BGR (3-channel)
    if len(img.shape) == 2 or img.shape[2] != 3:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    denoised = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    # Convert to grayscale for sharpening, then blend back to BGR for output
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    sharpened_gray = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)
    
    # Convert sharpened grayscale back to BGR to maintain consistent output format
    sharpened_bgr = cv2.cvtColor(sharpened_gray, cv2.COLOR_GRAY2BGR)

    return sharpened_bgr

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

def apply_superres(img, sr_model, scale=2):
    """Applies super-resolution using a pre-loaded SR model."""
    if img.shape[0] < 50 or img.shape[1] < 50: # Skip if too small for SR
        return img # Return original if too tiny

    # Ensure image is BGR for SR model
    if len(img.shape) == 2 or img.shape[2] != 3:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    try:
        result = sr_model.upsample(img)
        return result
    except Exception as e:
        print(f"[ERROR] Super-resolution failed: {e}. Returning original image.")
        return img

def process_plate_with_easyocr(plate_img, reader, return_conf=True):
    """
    Performs OCR on a plate image using EasyOCR, with pre-processing and post-processing.
    Groups detected text blocks into lines for the final plate number.
    """
    best_text = ""
    best_conf = 0.0

    # 1. Image Enhancement (using global optimal parameters)
    pre_img = enhance_plate_image(plate_img, clahe_clip=OPTIMAL_CLAHE_CLIP, sigma=OPTIMAL_SIGMA)
    
    # EasyOCR can work directly on various image sizes, but consistent input helps
    # You can resize here if you want a fixed size for EasyOCR, e.g., 640x640
    # resized_img = cv2.resize(pre_img, (640, 640)) 
    # For now, let's pass the super-resolved image directly

    # 2. Perform OCR Inference with EasyOCR
    # reader.readtext returns (bbox, text, confidence) for each detected block
    results = reader.readtext(pre_img) 
    
    if not results:
        return ("", 0.0) if return_conf else ""

    char_data = []
    for (bbox, text, conf) in results:
        # EasyOCR's bbox is usually 4 points, approximate center for clustering
        cx = int((bbox[0][0] + bbox[1][0] + bbox[2][0] + bbox[3][0]) / 4)
        cy = int((bbox[0][1] + bbox[1][1] + bbox[2][1] + bbox[3][1]) / 4)
        char_data.append((cx, cy, text, conf)) # text is now a word/segment, not a single char

    if len(char_data) < 1:
        return ("", 0.0) if return_conf else ""

    # --- Post-processing: Sort and Group Text Blocks ---
    # Need to normalize y-coordinate spread based on image height for dynamic threshold
    img_height = pre_img.shape[0]
    # Adjust these thresholds based on observations with EasyOCR output
    # EasyOCR often groups words well, so a simple y-clustering might be enough
    DYNAMIC_SINGLE_LINE_THRESHOLD_EASYOCR = 0.05 * img_height # 5% of height
    DYNAMIC_DBSCAN_EPS_EASYOCR = 0.03 * img_height # 3% of height

    ys = [cy for _, cy, _, _ in char_data]
    y_spread = np.max(ys) - np.min(ys)

    if y_spread < DYNAMIC_SINGLE_LINE_THRESHOLD_EASYOCR:
        # Assume single line plate: sort by x-coordinate and concatenate
        sorted_texts = sorted(char_data, key=lambda x: x[0])
        combined_text = ''.join([t for _, _, t, _ in sorted_texts])
        avg_conf = np.mean([conf for _, _, _, conf in sorted_texts])
    else:
        # Assume multi-line plate: cluster by y-coordinate using DBSCAN
        coords_y = np.array([[cy] for _, cy, _, _ in char_data])
        db = DBSCAN(eps=DYNAMIC_DBSCAN_EPS_EASYOCR, min_samples=1).fit(coords_y)
        labels = db.labels_

        lines_dict = {}
        for i, label in enumerate(labels):
            if label not in lines_dict:
                lines_dict[label] = []
            lines_dict[label].append(char_data[i])
        
        sorted_line_keys = sorted(lines_dict.keys(), key=lambda k: np.mean([c[1] for c in lines_dict[k]]))
        
        reconstructed_lines = []
        all_confs = []

        for key in sorted_line_keys:
            line_texts = lines_dict[key]
            line_texts.sort(key=lambda x: x[0]) # Sort segments within line by x-coordinate
            line_string = ''.join([t for _, _, t, _ in line_texts])
            reconstructed_lines.append(line_string)
            all_confs.extend([conf for _, _, _, conf in line_texts])

        # Combine lines as desired (e.g., merge or space separated)
        if len(reconstructed_lines) > 1:
            combined_text = f"{reconstructed_lines[0]}{reconstructed_lines[1]}" # Or use " " for space
        else:
            combined_text = reconstructed_lines[0] if reconstructed_lines else ""
        
        avg_conf = np.mean(all_confs) if all_confs else 0.0

    final_text = validate_and_reorder(combined_text)

    # print(f"[EASYOCR DEBUG] Raw EasyOCR: {combined_text}, Final: {final_text}, Conf: {avg_conf:.2f}")
    return (final_text, avg_conf) if return_conf else final_text


# --- Main OCR Function with Heuristics ---
def ocr_plate_yolo(plate_img_input, return_conf=False, join_style="merge"):
    """
    Performs OCR on a plate image using YOLO, with pre-processing and post-processing.
    Uses globally defined optimal enhancement parameters and dynamic thresholds.
    """
    # 1. Image Enhancement
    pre_img = enhance_plate_image(plate_img_input, clahe_clip=OPTIMAL_CLAHE_CLIP, sigma=OPTIMAL_SIGMA)
    
    # 2. Resize for OCR Model Input
    # This is the ONLY resize to the OCR model's expected input size
    resized_img = cv2.resize(pre_img, (OCR_TARGET_IMG_SIZE, OCR_TARGET_IMG_SIZE))

    # 3. Perform OCR Inference
    results = ocr_model(resized_img, save=False, conf=0.25, iou=0.15)[0]
    
    if not results or len(results.boxes) == 0:
        return ("", 0.0) if return_conf else ""

    char_data = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cls = int(box.cls[0].item())
        char = ocr_model.names[cls]
        conf = float(box.conf[0].item())
        char_data.append((cx, cy, char, conf))

    if len(char_data) < 1: # Changed from < 2 to < 1, as a single char might be valid
        text = ''.join([c for _, _, c, _ in char_data])
        conf = np.mean([conf for _, _, _, conf in char_data]) if char_data else 0.0
        return (text, conf) if return_conf else text

    # --- Post-processing: Sort and Group Characters ---

    # Calculate dynamic thresholds based on OCR_TARGET_IMG_SIZE
    dynamic_single_line_threshold = MAX_VERTICAL_DIST_THRESHOLD_NORMALIZED * OCR_TARGET_IMG_SIZE
    dynamic_dbscan_eps = DBSCAN_EPS_NORMALIZED * OCR_TARGET_IMG_SIZE

    ys = [cy for _, cy, _, _ in char_data]
    y_spread = np.max(ys) - np.min(ys)

    if y_spread < dynamic_single_line_threshold:
        # Single line plate
        sorted_chars = sorted(char_data, key=lambda x: x[0]) # Sort by x-coordinate
        text = ''.join([c for _, _, c, _ in sorted_chars])
        conf = np.mean([conf for _, _, _, conf in sorted_chars])
    else:
        # Multi-line plate: Apply DBSCAN for clustering
        coords_y = np.array([[cy] for _, cy, _, _ in char_data])
        # Use dynamic_dbscan_eps for DBSCAN
        db = DBSCAN(eps=dynamic_dbscan_eps, min_samples=1).fit(coords_y)
        labels = db.labels_

        # Group characters by cluster label
        lines_dict = {}
        for i, label in enumerate(labels):
            if label not in lines_dict:
                lines_dict[label] = []
            lines_dict[label].append(char_data[i])
        
        # Sort lines by their average y-coordinate to ensure top line is first
        sorted_line_keys = sorted(lines_dict.keys(), key=lambda k: np.mean([c[1] for c in lines_dict[k]]))
        
        reconstructed_lines = []
        all_confs = []

        for key in sorted_line_keys:
            line_chars = lines_dict[key]
            line_chars.sort(key=lambda x: x[0]) # Sort characters within line by x-coordinate
            line_string = ''.join([c for _, _, c, _ in line_chars])
            reconstructed_lines.append(line_string)
            all_confs.extend([conf for _, _, _, conf in line_chars])

        text1 = reconstructed_lines[0] if len(reconstructed_lines) > 0 else ""
        text2 = reconstructed_lines[1] if len(reconstructed_lines) > 1 else ""

        if join_style == "merge":
            text = text1 + text2
        elif join_style == "space":
            text = f"{text1} {text2}"
        elif join_style == "newline":
            text = f"{text1}\n{text2}"
        else:
            text = text1 + text2
        
        conf = np.mean(all_confs) if all_confs else 0.0

    text = validate_and_reorder(text)

    # print(f"[OCR DEBUG] Raw OCR: {text}, Conf: {conf:.2f}")
    return (text, conf) if return_conf else text

# === VIDEO PROCESSING LOGIC ===
# LINE_Y = 500  # Trigger line Y-coordinate (adjust based on your video resolution)
# TRIGGER_MARGIN = 40  # Allow small margin for crossing

def process_video(frame):
    """
    Main function to process each video frame:
    - Detects license plates.
    - Filters plates crossing a trigger line.
    - Crops, super-resolves, and performs OCR on the best plate.
    - Annotates the frame and updates the global display image.
    """
    global vehicle_count, frame_count, display_image, superres_model # Access global superres_model
    frame_count += 1
    t0 = time.time()
    annotated = frame.copy()
    
    # # Draw trigger line
    # cv2.line(annotated, (0, LINE_Y), (annotated.shape[1], LINE_Y), (255, 0, 0), 2)

    # Perform plate detection
    results = plate_model(frame,conf=0.50,iou=0.20, half=True)[0] # Use verbose=False to keep console clean

    best_plate_conf = 0.0
    best_plate_crop_for_save = None # To save the upscaled crop
    best_bbox = None
    best_plate_text = ""

    for box in results.boxes:
        # Filter for persons only (YOLO COCO class 0)
        # if hasattr(box, 'cls'):
        #     cls_id = int(box.cls[0].item()) if hasattr(box.cls[0], 'item') else int(box.cls[0])
        #     if cls_id != 0:
        #         continue
        # else:
        #     continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        # Add padding to the detected person bounding box
        x1, y1, x2, y2 = add_padding(x1, y1, x2, y2, frame.shape)
        vehicle_count += 1

        # Save person crop and full frame
        person_crop = frame[y1:y2, x1:x2]
        person_img_path = os.path.join(PLATE_CROPS_DIR, f"person_{vehicle_count}.jpg")
        frame_img_path = os.path.join(VEHICLE_CROPS_DIR, f"frame_{vehicle_count}.jpg")
        cv2.imwrite(person_img_path, person_crop)
        cv2.imwrite(frame_img_path, frame)

        print(f"[INFO] Person {vehicle_count} detected.")

        # Annotate the main frame
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated, f"Person", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Display FPS and vehicle count on the annotated frame
    elapsed = time.time() - t0
    fps = 1.0 / elapsed if elapsed > 0 else 0
    cv2.putText(annotated, f"Vehicles: {vehicle_count} | FPS: {fps:.2f}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    # Update global image for web stream
    with frame_lock:
        display_image = annotated.copy()

# TRIGGER_Y1 = LINE_Y - TRIGGER_MARGIN
# TRIGGER_Y2 = LINE_Y + TRIGGER_MARGIN

from datetime import datetime

# Define the two line positions
LINE_Y_TOP = 600
LINE_Y_BOTTOM = 450
import traceback
import os
from datetime import datetime


def process_video2(frame):
    global vehicle_count, frame_count, display_image

    frame_count += 1
    t0 = time.time()
    annotated = frame.copy()

    try:
        # Run plate detection
        results = plate_model(frame, device="cuda:0", verbose=False, conf=0.25)[0]

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, y1, x2, y2 = add_padding(x1, y1, x2, y2, frame.shape)

            # Optional: draw rectangle on annotated frame
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

            vehicle_count += 1

        # Draw FPS overlay
        elapsed = time.time() - t0
        fps = 1.0 / elapsed if elapsed > 0 else 0
        cv2.putText(annotated, f"Plates: {vehicle_count} | FPS: {fps:.2f}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        with frame_lock:
            display_image = annotated.copy()

    except Exception as e:
        print("[ERROR]", e)
        traceback.print_exc()

        


MAX_RTSP_RETRIES = 1000 # Max attempts to restart the FFmpeg process
RTSP_RETRY_DELAY_SEC = 5 # Seconds to wait before retrying

import queue
import threading

# Global frame queue with a maximum size to prevent memory issues
frame_queue = queue.Queue(maxsize=10)  # Adjust queue size as needed
processing_active = True

def frame_processor():
    """Worker thread function to process frames from the queue"""
    while processing_active or not frame_queue.empty():
        try:
            # Get frame with timeout to allow checking processing_active
            image = frame_queue.get(timeout=1.0)
            if image is None:  # Sentinel value to stop the thread
                break
                
            try:
                process_video2(image)
            except Exception as e:
                print(f"[ERROR] Error in frame processing: {e}")
            finally:
                frame_queue.task_done()
        except queue.Empty:
            continue

def rtsp_frame_generator(rtsp_url, width=640, height=640):
    """
    Captures frames from an RTSP stream using FFmpeg and processes them.
    Uses a separate thread for processing to prevent blocking.
    """
    global processing_active
    print("Starting RTSP frame generator...")
    
    # Start frame processing thread
    processing_thread = threading.Thread(target=frame_processor, daemon=True)
    processing_thread.start()
    
    ffmpeg_cmd = [
        "ffmpeg",
        "-loglevel", "error",  # Reduced verbosity for better performance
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
    frame_count = 0
    last_log_time = time.time()
    
    while retries < MAX_RTSP_RETRIES and processing_active:
        pipe = None
        try:
            print(f"[INFO] Attempting to start FFmpeg process (Retry {retries + 1}/{MAX_RTSP_RETRIES})...")
            pipe = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE, bufsize=10**8, stderr=subprocess.PIPE)
            
            frame_size = width * height * 3
            frame_count = 0
            last_log_time = time.time()

            while processing_active:
                # Non-blocking read check
                if pipe.poll() is not None:
                    print("[WARN] FFmpeg process ended unexpectedly.")
                    break
                    
                # Read frame
                raw_image = pipe.stdout.read(frame_size)
                
                if not raw_image:
                    print("[WARN] No frame data received from FFmpeg.")
                    break
                    
                if len(raw_image) != frame_size:
                    print(f"[WARN] Incomplete frame received ({len(raw_image)}/{frame_size} bytes).")
                    continue

                try:
                    image = np.frombuffer(raw_image, dtype='uint8').reshape((height, width, 3))
                    
                    # Put frame in queue (non-blocking with timeout)
                    try:
                        if frame_queue.qsize() < 5:  # Only add if queue isn't full
                            frame_queue.put(image, timeout=0.1)
                            frame_count += 1
                            
                            # Log FPS every 5 seconds
                            current_time = time.time()
                            if current_time - last_log_time >= 5.0:
                                fps = frame_count / (current_time - last_log_time)
                                print(f"[STATUS] Processing at {fps:.1f} FPS | Queue size: {frame_queue.qsize()}")
                                last_log_time = current_time
                                frame_count = 0
                                
                    except queue.Full:
                        print("[WARN] Frame queue full, dropping frame...")
                        
                except Exception as e:
                    print(f"[ERROR] Frame processing error: {e}")
                    continue

        except Exception as e:
            print(f"[ERROR] RTSP stream processing failed: {e}. Retrying in {RTSP_RETRY_DELAY_SEC} seconds...")
            # If FFmpeg itself crashes or other Python errors occur
        finally:
            if pipe and pipe.poll() is None: # If pipe is still running
                print("[INFO] Terminating FFmpeg process...")
                pipe.terminate()
                try:
                    pipe.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    print("[WARN] FFmpeg did not exit in time, forcing kill.")
                    pipe.kill()
                    pipe.wait()

            retries += 1
            time.sleep(RTSP_RETRY_DELAY_SEC) # Wait before retrying
    
    # Cleanup
    processing_active = False
    frame_queue.put(None)  # Signal processor thread to exit
    try:
        processing_thread.join(timeout=5.0)
    except Exception as e:
        print(f"[WARN] Error stopping processing thread: {e}")

    print(f"[ERROR] RTSP stream terminated after {MAX_RTSP_RETRIES} retries. Could not establish a stable connection.")

from fastapi import FastAPI, Response
from fastapi.responses import HTMLResponse, StreamingResponse
import threading
import time
import cv2
import numpy as np
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
# Ensure the plates directory exists before mounting
os.makedirs("output/plates", exist_ok=True)
app = FastAPI()
# Update this line
app.mount("/plates", StaticFiles(directory=PLATE_CROPS_DIR), name="plates")

# Ensure directory exists
os.makedirs(PLATE_CROPS_DIR, exist_ok=True)
# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
frame_lock = threading.Lock()
display_image = None

# === FastAPI Endpoints ===

@app.get("/", response_class=HTMLResponse)
async def index():
    """Serves the HTML page for the live video feed and latest plate crops."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Live Plate Detection</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                margin: 20px;
                background-color: #f0f0f0;
                text-align: center;
            }
            .container {
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                background: white;
                border-radius: 8px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            h2 {
                color: #333;
                margin-bottom: 10px;
            }
            .status {
                margin: 10px 0;
                padding: 10px;
                background: #e9ecef;
                border-radius: 4px;
                font-family: monospace;
            }
            img {
                border: 1px solid #ccc;
                border-radius: 8px;
                box-shadow: 2px 2px 8px rgba(0,0,0,0.1);
            }
            #video {
                max-width: 100%;
                margin-bottom: 20px;
            }
            .gallery {
                display: flex;
                flex-wrap: wrap;
                justify-content: center;
                gap: 10px;
                margin-top: 20px;
            }
            .gallery img {
                width: 180px;
                height: auto;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h2>Live Vehicle & Plate Detection</h2>
            <div class="status" id="status">Status: Connecting to video feed...</div>
            <img id="video" src="/video_feed" />

            <h3>Recent Plate Captures</h3>
            <div class="gallery" id="plate-gallery">
                <!-- Plate images will be loaded here -->
            </div>
        </div>

        <script>
            const video = document.getElementById('video');
            const statusDiv = document.getElementById('status');
            const gallery = document.getElementById('plate-gallery');

            video.onload = () => {
                statusDiv.textContent = 'Status: Connected';
            };

            video.onerror = () => {
                statusDiv.textContent = 'Status: Error loading video feed. Reconnecting...';
                setTimeout(() => {
                    video.src = '/video_feed?t=' + new Date().getTime();
                }, 2000);
            };

            // Refresh the video every 5 seconds
            setInterval(() => {
                video.src = video.src.split('?')[0] + '?t=' + new Date().getTime();
            }, 5000);

            // Fetch and update the plate gallery every 5 seconds
            async function loadPlateImages() {
                try {
                    const response = await fetch('/plates/');
                    const text = await response.text();
                    const parser = new DOMParser();
                    const html = parser.parseFromString(text, 'text/html');
                    const links = html.querySelectorAll('a');
                    let images = Array.from(links)
                        .map(a => a.getAttribute('href'))
                        .filter(href => href.endsWith('.jpg'))
                        .sort()
                        .reverse()
                        .slice(0, 10);  // show latest 10

                    gallery.innerHTML = '';
                    for (let img of images) {
                        const imgElem = document.createElement('img');
                        imgElem.src = '/plates' + img + '?t=' + new Date().getTime();
                        gallery.appendChild(imgElem);
                    }
                } catch (err) {
                    console.error('Error loading plate images:', err);
                }
            }

            setInterval(loadPlateImages, 5000);  // Refresh gallery every 5s
            loadPlateImages();  // Load initially
        </script>
    </body>
    </html>
    """

def generate_stream():
    """Generates the MJPEG stream for the web page."""
    last_frame_time = time.time()
    frame_count = 0
    fps = 0
    
    try:
        while True:
            start_time = time.time()
            
            with frame_lock:
                if display_image is None:
                    # Create a black frame with loading message
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(frame, "Waiting for video stream...", (50, 240), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                else:
                    frame = display_image.copy()
                
                # Add FPS counter
                frame_count += 1
                if time.time() - last_frame_time >= 1.0:  # Update FPS every second
                    fps = frame_count / (time.time() - last_frame_time)
                    frame_count = 0
                    last_frame_time = time.time()
                
                if fps > 0:
                    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Encode the frame as JPEG
                success, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not success:
                    continue
                
                frame_bytes = buffer.tobytes()
            
            # Yield the frame in the format expected by MJPEG
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n'
                   b'\r\n' + frame_bytes + b'\r\n')
            
            # Control frame rate
            elapsed = time.time() - start_time
            time_to_wait = max(0, 0.03 - elapsed)  # Target ~30 FPS
            time.sleep(time_to_wait)
            
    except GeneratorExit:
        print("[INFO] Client closed stream connection.")
    except Exception as e:
        print(f"[ERROR] Stream generation failed: {e}")
    finally:
        print("[INFO] Stream connection closed.")

@app.get("/video_feed")
async def video_feed():
    """Endpoint for the MJPEG video stream."""
    return StreamingResponse(
        generate_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0"
        }
    )

# === Startup Event: Load Models and Start RTSP Thread ===
@app.on_event("startup")
async def startup_event():
    """Loads models and starts the RTSP frame generator thread on application startup."""
    global plate_model, ocr_model, superres_model, display_image # Declare globals for assignment
    
    # Initialize display image with a black frame
    display_image = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(display_image, "Loading models...", (50, 240), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Load plate detection model in a separate thread to avoid blocking
    def load_models():
        global plate_model, display_image
        try:
            plate_model = YOLO(PLATE_MODEL_PATH)
            print(f"[INFO] Plate detection model loaded from: {PLATE_MODEL_PATH}")
            
            # Update display image
            with frame_lock:
                display_image = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(display_image, "Models loaded. Starting video...", (30, 240), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Start RTSP frame generator in a separate thread
            rtsp_url = "rtsp://admin:Admin@123@103.110.239.201:563/live"
            # rtsp_url="rtsp://admin:Admin@123@103.110.239.201:563/live"
            print("[INFO] Starting RTSP frame generator thread...")
            rtsp_thread = threading.Thread(
                target=rtsp_frame_generator, 
                args=(rtsp_url, 1280, 720),  # Higher resolution for better quality
                daemon=True
            )
            rtsp_thread.start()
            
        except Exception as e:
            error_msg = f"Error loading models: {str(e)}"
            print(f"[ERROR] {error_msg}")
            with frame_lock:
                display_image = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(display_image, error_msg, (30, 220), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(display_image, "Check server logs for details.", (30, 260), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # Start model loading in a separate thread
    model_thread = threading.Thread(target=load_models, daemon=True)
    model_thread.start()

# === Main Execution ===
if __name__ == "__main__":
    import uvicorn
    import subprocess # Import subprocess here for rtsp_frame_generator
    # Ensure ffmpeg is available
    try:
        subprocess.run(["ffmpeg", "-version"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        print("[ERROR] FFmpeg is not found. Please install FFmpeg and ensure it's in your system's PATH.")
        exit(1)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] FFmpeg check failed: {e}")
        exit(1)

    print("[INFO] Starting FastAPI application...")
    uvicorn.run("number_plate_deduction:app", host="0.0.0.0", port=8001, reload=True)
    # IMPORTANT: Replace "your_module_name" with the actual name of your Python file (e.g., "main" if your file is main.py)
