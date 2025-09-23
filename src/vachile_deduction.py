import cv2
import numpy as np
import os
import time
from concurrent.futures import ThreadPoolExecutor
from ultralytics import YOLO
import cv2
from cv2.dnn_superres import DnnSuperResImpl_create

vehicle_model = YOLO("/mnt/additional-disk/boxmot/weights/license_plate_detector.pt")
# Thread pool for saving images
_vehicle_save_pool = ThreadPoolExecutor(max_workers=4)


# Load the SR model once
_sr = DnnSuperResImpl_create()
_sr.readModel("/mnt/additional-disk/boxmot/weights/EDSR_x2.pb")   # path to your super-resolution model
_sr.setModel("edsr", 4)       # model type + scale factor


def upscale_plate(img):
    try:
        return _sr.upsample(img)
    except Exception as e:
        print(f"[SR] Error upscaling image: {e}")
        return img 

# ✅ resize and pad crop to fixed size (150x150)
def resize_with_padding(image, target_size=150):
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    padded = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    padded[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return padded


def _save_vehicle_images(plate_path, plate_out, frame_path, frame):
    try:
        # ✅ resize plate before saving
        plate_out = upscale_plate(plate_out)
        plate_out = resize_with_padding(plate_out, 150)
        cv2.imwrite(plate_path, plate_out)
        cv2.imwrite(frame_path, frame)
    except Exception as e:
        print(f"[VEHICLE_MODEL] Error saving images: {e}")
        
def run_vehicle_model(frames, model_path=vehicle_model, conf=0.10, iou=0.5,save=True,
                      save_dir="/mnt/additional-disk/boxmot/src/vehicle_detections",
                      device="cuda:0"):
    
    if not frames:
        print("no frames")
        return []

    # Track cache to avoid duplicate saves per track_id
    if not hasattr(run_vehicle_model, "saved_ids"):
        run_vehicle_model.saved_ids = set()

    # Handle single frame input
    if not isinstance(frames, (list, tuple)):
        frames = [frames]

    # Create directories
    os.makedirs(save_dir, exist_ok=True)
    plates_dir = os.path.join(save_dir, "plates")
    frames_dir = os.path.join(save_dir, "frames")
    os.makedirs(plates_dir, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)

    try:
        if isinstance(model_path, str):
            model = load_model(model_path)
        else:
            model = model_path

        results = model.track(
            frames,
            conf=conf,
            iou=iou,
            device=device,
            half=True if 'cuda' in device else False,
            verbose=True,
            tracker="bytetrack.yaml"
        )

        for frame, result in zip(frames, results):
            # print(model.names)
            # print("RAW YOLO CLASSES:", result.boxes.cls.cpu().numpy())
            # print("RAW CONFIDENCE:", result.boxes.conf.cpu().numpy())

            if result.boxes is None or len(result.boxes) == 0:
                print("[WARNING] No detections in frame")
                continue

            # Get track IDs or assign pseudo IDs
            if hasattr(result.boxes, "id") and result.boxes.id is not None:
                track_ids = result.boxes.id.cpu().numpy().astype(int)
            else:
                track_ids = np.arange(len(result.boxes))

            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()

            for track_id, box, conf in zip(track_ids, boxes, confs):
                if conf < 0.90:
                    continue

                x1, y1, x2, y2 = map(int, box)
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = frame[y1:y2, x1:x2]
                timestamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime(time.time() + 19800))

                # Save only once per track_id
                if track_id not in run_vehicle_model.saved_ids:
                    plate_path = os.path.join(plates_dir, f"{track_id}_{timestamp}.jpg")
                    frame_path = os.path.join(frames_dir, f"{track_id}_{timestamp}.jpg")
                    print("image saving", plate_path, frame_path)

                    _vehicle_save_pool.submit(_save_vehicle_images, plate_path, crop, frame_path, frame)
                    run_vehicle_model.saved_ids.add(track_id)

        return results

    except Exception as e:
        print(f"[VEHICLE_MODEL] Error during inference or saving: {e}")
        return []
