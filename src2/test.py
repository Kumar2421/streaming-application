import cv2
import easyocr
from ultralytics import YOLO
import numpy as np
import os
import subprocess


ocr_model="/home/quadro/boxmot/src2/ocr_plate_train/ocr_char_model/weights/best.pt"    
ocr_model=YOLO(ocr_model)
deduction_model="/home/quadro/boxmot/src/weights/model_training/license-plate-finetune-v1m.pt"
deduction_model=YOLO(deduction_model)

OUTPUT_DIR = "output"
PLATE_CROPS_DIR = os.path.join(OUTPUT_DIR, "plates")
VEHICLE_CROPS_DIR = os.path.join(OUTPUT_DIR, "vehicles")
os.makedirs(PLATE_CROPS_DIR, exist_ok=True)
os.makedirs(VEHICLE_CROPS_DIR, exist_ok=True)



def rtsp_frame_generator(rtsp_url, width=720, height=1280,timeout_sec=5):
     print("Starting RTSP frame generator...")     
     ffmpeg_cmd = [
         'ffmpeg',
         '-rtsp_transport', 'tcp',
         '-err_detect', 'ignore_err',
         '-i', rtsp_url,
         '-pix_fmt', 'bgr24',
         '-s', f'{width}x{height}',
         '-vcodec', 'rawvideo',
         '-an', '-sn',
         '-f', 'image2pipe',
         '-'
     ]  
     pipe = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE, bufsize=10**8)
     frame_count =0
     while True:
         raw_image = pipe.stdout.read(720 * 1280 * 3)  # change to your stream resolution
         if not raw_image:
             break
         image = np.frombuffer(raw_image, dtype='uint8')
         image = image.reshape((720, 1280, 3))  # height, width, channels
         headless = False  # Set to False if GUI is available
         frame_count += 1         
         print(f"[FRAME] Processing frame {frame_count}")        
         process_video(image)
         if not headless:
             #  cv2.imshow("RTSP", image)
            #  run_plate_detection_ocr(image,fream_id=0)
             if cv2.waitKey(1) & 0xFF == ord("q"):
                  break
         else:
             # Just print progress or save frames if needed
             print("Frame received:", image.shape)    
             pipe.terminate()
     print("RTSP stream terminated.")
import re

# --- Optional Format Validator for Indian plates ---
def validate_and_reorder(text):
    pattern = re.compile(r"([A-Z]{2})(\d{2})([A-Z]{1,2})(\d{4})")
    match = pattern.match(text)
    if match:
        return ''.join(match.groups())
    return text

def enhance_plate_image(img, save_path="enhance_plate_image",clahe_clip=3.0, sigma=2.0):
    if len(img.shape) == 2 or img.shape[2] != 3:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    img = cv2.resize(img, (640, 640))
    denoised = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    sharpened = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)
    os.mkdir(save_path,exit=False)
    if save_path is not None:
        cv2.imwrite(save_path, sharpened)

    return sharpened

def add_padding(x1, y1, x2, y2, img_shape, padding_ratio=0.05):
    h, w = img_shape[:2]
    pad_x = int((x2 - x1) * padding_ratio)
    pad_y = int((y2 - y1) * padding_ratio)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)
    return x1, y1, x2, y2


import time

frame_count=0
vehicle_count=0
def process_video(frame):
    global vehicle_count, frame_count
    frame_count += 1
    t0 = time.time()
    annotated = frame.copy()
    
    results = deduction_model(frame)[0]

    best_plate_conf = 0.0
    best_plate_crop = None
    best_bbox = None
    best_plate_text = ""

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1, x2, y2 = add_padding(x1, y1, x2, y2, frame.shape)

        plate_crop = frame[y1:y2, x1:x2]

        # Skip if too small
        if plate_crop.shape[0] < 10 or plate_crop.shape[1] < 50:
            print("[SKIP] Plate too small for OCR")
            continue

        # Apply super-resolution for better plate quality
        try:
            plate_crop_up = apply_superres(plate_crop)
            # Additional upscaling if needed (optional)
            if plate_crop_up.shape[0] < 100:  # If still too small
                plate_crop_up = cv2.resize(plate_crop_up, (0, 0), fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        except Exception as e:
            print(f"[WARNING] Super-resolution failed: {e}. Falling back to basic upscaling")
            plate_crop_up = cv2.resize(plate_crop, (0, 0), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)

        # Get OCR + confidence
        plate_text, conf = ocr_plate_yolo(plate_crop_up, return_conf=True)
        # plate_text = fix_common_errors(plate_text)

        if conf > best_plate_conf:
            best_plate_conf = conf
            best_plate_crop = plate_crop_up
            best_bbox = (x1, y1, x2, y2)
            best_plate_text = plate_text

    if best_plate_crop is not None and best_plate_conf > 0.3:
        vehicle_count += 1

        # Save images
        plate_img_path = f"{PLATE_CROPS_DIR}/plate_{vehicle_count}.jpg"
        plate_img_path = f"{PLATE_CROPS_DIR}/plate_crop_up_{plate_crop_up}.jpg"
        vehicle_img_path = f"{VEHICLE_CROPS_DIR}/vehicle_{vehicle_count}.jpg"
        cv2.imwrite(plate_img_path, best_plate_crop)
        cv2.imwrite(vehicle_img_path, frame)

        print(f"[INFO] Vehicle {vehicle_count}: OCR Result: {best_plate_text} (Conf: {best_plate_conf:.2f})")

        # Annotate best result
        x1, y1, x2, y2 = best_bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated, f"{best_plate_text} ({best_plate_conf:.2f})", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Optionally send webhook
        # send_webhook(vehicle_img_path, plate_img_path, best_plate_text, vehicle_count)

    # Annotate FPS and count
    elapsed = time.time() - t0
    fps = 1.0 / elapsed if elapsed > 0 else 0
    cv2.putText(annotated, f"Vehicles: {vehicle_count} | FPS: {fps:.2f}", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    # # Display result
    # cv2.imshow("Detection", annotated)
    # if cv2.waitKey(1) & 0xFF == ord("q"):
    #     return     
    

from cv2.dnn_superres import DnnSuperResImpl_create

def apply_superres(img, scale=2):
    sr = DnnSuperResImpl_create()
    sr.readModel("/home/quadro/boxmot/src2/ocr_plate_train/ocr_char_model/EDSR_x2.pb")  # Download from OpenCV model zoo
    sr.setModel("edsr", scale)
    return sr.upsample(img)

from sklearn.cluster import KMeans , DBSCAN


# --- Main OCR Function with Grid Search, Clustering, Heuristics ---
def ocr_plate_yolo(plate_img, return_conf=False, join_style="merge"):
    best_conf = 0.0
    best_text = ""
    best_enhanced = None

    for clahe in [2.0, 3.0]:
        for sigma in [1.0, 2.0]:
            pre_img = enhance_plate_image(plate_img, clahe_clip=clahe, sigma=sigma)
            resized_img = cv2.resize(pre_img, (640, 640))

            results = ocr_model(resized_img, save=False, iou=0.15)[0]
            if not results or len(results.boxes) == 0:
                continue

            results1= results.copy()
               
            char_data = []
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cls = int(box.cls[0].item())
                char = ocr_model.names[cls]
                conf = float(box.conf[0].item())
                char_data.append((cx, cy, char, conf))

            if len(char_data) < 2:
                continue

            ys = [cy for _, cy, _, _ in char_data]
            y_spread = np.max(ys) - np.min(ys)
            SINGLE_LINE_THRESHOLD = 25

            if y_spread < SINGLE_LINE_THRESHOLD:
                sorted_chars = sorted(char_data, key=lambda x: x[0])
                text = ''.join([c for _, _, c, _ in sorted_chars])
                conf = np.mean([conf for _, _, _, conf in sorted_chars])
            else:
                coords_y = np.array([[cy] for _, cy, _, _ in char_data])
                db = DBSCAN(eps=15, min_samples=1).fit(coords_y)
                labels = db.labels_

                line1, line2 = [], []
                for i, label in enumerate(labels):
                    cx, cy, char, conf = char_data[i]
                    if label == 0:
                        line1.append((cx, cy, char, conf))
                    else:
                        line2.append((cx, cy, char, conf))

                avg_y1 = np.mean([cy for _, cy, _, _ in line1])
                avg_y2 = np.mean([cy for _, cy, _, _ in line2])
                if avg_y1 > avg_y2:
                    line1, line2 = line2, line1

                line1 = sorted(line1, key=lambda x: x[0])
                line2 = sorted(line2, key=lambda x: x[0])

                text1 = ''.join([c for _, _, c, _ in line1])
                text2 = ''.join([c for _, _, c, _ in line2])
                conf = np.mean([conf for _, _, _, conf in line1 + line2])

                if join_style == "merge":
                    text = text1 + text2
                elif join_style == "space":
                    text = f"{text1} {text2}"
                elif join_style == "newline":
                    text = f"{text1}\n{text2}"
                else:
                    text = text1 + text2

            # text = correct_common_ocr_errors(text)
            text = validate_and_reorder(text)

            if conf > best_conf:
                best_conf = conf
                best_text = text
                best_enhanced = pre_img

    if return_conf:
        return best_text, best_conf
    return best_text

rstp_url="rtsp://admin:Admin@123@103.110.239.201:563/live"
# # rtsp://admin:Admin@123@103.110.239.201:563/live
rtsp_frame_generator(rstp_url)