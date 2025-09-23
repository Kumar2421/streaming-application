# from pathlib import Path
# from ultralytics import YOLO
# from boxmot.tracker_zoo import create_tracker
# from boxmot.utils import ROOT, WEIGHTS
# # from utils import write_MOT_results
# import argparse
# import torch
# import cv2
# import numpy as np
# import torchvision.transforms as transforms
# import onnxruntime as ort
# from PIL import Image
# # from preprocessing import Preprocessor
# # # from face_quality_assisment import assess_face_quality_faceqnet
# # from get_embedding import update_embeddings
# import os
# # from config import DATASET_FOLDER, OUTPUT_FOLDER,EMBEDDINGS_FILE, LABELS_FILE, PROCESSED_FILE,INPUT_FOLDER
# # from recognition import recognize_and_move_faces
# # from get_Tracker_id import TrackWrapper
# import time
# # from datetime import datetime
# # import json




# # ----------- load face quality scrfd model ------------


# # scrfd_session = ort.InferenceSession("examples/weights/det_10g.onnx", providers=["CPUExecutionProvider"])


# # # ======================= SCRFD settings ==========================

# # SCRFD_INPUT_SIZE = (640, 640)
# # SCRFD_MEAN = [127.5, 127.5, 127.5]
# # SCRFD_STD = [128.0, 128.0, 128.0]



# # def postprocess_scrfd(outputs, original_size, conf_thresh=0.6, iou_thresh=0.4):
# #     strides = [8, 16, 32]
# #     cls_outputs = outputs[:3]
# #     bbox_outputs = outputs[3:6]

# #     all_boxes = []
# #     all_scores = []

# #     for idx, stride in enumerate(strides):
# #         cls_pred = cls_outputs[idx]  # [N, 1]
# #         bbox_pred = bbox_outputs[idx]  # [N, 4]

# #         height, width = SCRFD_INPUT_SIZE
# #         fm_h, fm_w = height // stride, width // stride

# #         anchors = generate_anchors(fm_h, fm_w, stride, num_anchors=2)
# #         scores = cls_pred.squeeze(-1)
# #         mask = scores > conf_thresh
# #         scores = scores[mask]

# #         if scores.shape[0] == 0:
# #             continue

# #         bboxes = bbox_pred[mask]
# #         anchors = anchors[mask]

# #         boxes = decode_bboxes(anchors, bboxes, stride)
# #         all_boxes.append(boxes)
# #         all_scores.append(scores)

# #     if not all_boxes:
# #         return []

# #     all_boxes = np.vstack(all_boxes)
# #     all_scores = np.hstack(all_scores)

# #     # Rescale to original image size
# #     scale_x = original_size[1] / SCRFD_INPUT_SIZE[0]
# #     scale_y = original_size[0] / SCRFD_INPUT_SIZE[1]
# #     all_boxes[:, [0, 2]] *= scale_x
# #     all_boxes[:, [1, 3]] *= scale_y

# #     # Apply NMS
# #     indices = cv2.dnn.NMSBoxes(
# #         bboxes=all_boxes.tolist(),
# #         scores=all_scores.tolist(),
# #         score_threshold=conf_thresh,
# #         nms_threshold=iou_thresh
# #     )
# #     indices = np.array(indices).flatten() if len(indices) > 0 else []

# #     results = []
# #     for i in indices:
# #         x1, y1, x2, y2 = all_boxes[i].astype(int)
# #         score = all_scores[i]
# #         results.append([x1, y1, x2, y2, float(score)])

# #     return results


# # def generate_anchors(fm_h, fm_w, stride,num_anchors=2):
# #     shift_x = np.arange(0, fm_w) * stride
# #     shift_y = np.arange(0, fm_h) * stride
# #     shift_x, shift_y = np.meshgrid(shift_x, shift_y)
# #     base_anchors = np.stack([shift_x, shift_y], axis=-1).reshape(-1, 2)

# #     # Duplicate for multiple anchors
# #     anchors = np.repeat(base_anchors, num_anchors, axis=0)   # shape [N, 2]
# #     return anchors

# # def decode_bboxes(anchors, deltas, stride):
# #     x_center = anchors[:, 0] + deltas[:, 0] * stride
# #     y_center = anchors[:, 1] + deltas[:, 1] * stride
# #     w = np.exp(deltas[:, 2]) * stride
# #     h = np.exp(deltas[:, 3]) * stride

# #     x1 = x_center - w / 2
# #     y1 = y_center - h / 2
# #     x2 = x_center + w / 2
# #     y2 = y_center + h / 2

# #     boxes = np.stack([x1, y1, x2, y2], axis=-1)
# #     return boxes


# # def preprocess_scrfd(img):
# #     img_resized = cv2.resize(img, SCRFD_INPUT_SIZE)
# #     img_normalized = (img_resized - SCRFD_MEAN) / SCRFD_STD
# #     img_transposed = img_normalized.transpose(2, 0, 1)  # HWC to CHW
# #     img_input = np.expand_dims(img_transposed, axis=0).astype(np.float32)
# #     return img_input



# # ========================== tracking ==========================
# @torch.no_grad()
# def run(opt):
#     # Load model
#     model = YOLO(opt.yolo_model)
#     # output_info = scrfd_session.get_outputs()
#     # print("[INFO] SCRFD Model outputs:")
#     # for i, o in enumerate(output_info):
#     #     print(f" - Output {i}: name={o.name}, shape={o.shape}, type={o.type}")
#     tracker_config_path = Path("/home/quadro/boxmot/boxmot") / "configs" / f"{opt.tracking_method}.yaml"

#     # Setup custom tracker
#     tracker = create_tracker(
#         opt.tracking_method,
#         tracker_config_path,
#         opt.reid_model,
#         opt.device,
#         opt.half
#     )
#     print(f"[DEBUG] ROOT: {ROOT}")

#     # Run YOLOv8 prediction
#     results = model.predict(
#         source=opt.source,
#         imgsz=opt.imgsz,
#         conf=opt.conf,
#         iou=opt.iou,
#         classes=opt.classes,
#         show=False,
#         save=opt.save,
#         save_txt=opt.save_txt,
#         project=opt.project,
#         name=opt.name,
#         exist_ok=opt.exist_ok,
#         device=opt.device,
#         half=opt.half,
#         stream=True,
#         augment=True
#     )

# # ===============preprocessing====================

#     # preproc = Preprocessor(roi_mask=None, tta=True)

# # -============================================
#     for frame_id, result in enumerate(results):
#         frame = result.orig_img.copy()

# # ==================== PREPROCESS ===========================
#         # if not preproc.should_process():
#             # continue
        
#         # motion_mask = preproc.apply_motion_mask(frame)

#         # if preproc.skip_frame(motion_mask):
#         #     print(f"[SKIP] Low motion - Frame {frame_id}")
#         #     continue
#         # enhanced_frame = preproc.enhance_frame(masked_frame)
#         # === DETECTION ===
#         boxes = result.boxes
#         dets = boxes.data.cpu().numpy()[:, :6] if boxes and boxes.data.numel() else np.empty((0, 6))

# # ====================== TRACKING ============================
        
#         tracks = tracker.update(dets, result.orig_img)
#         track_data = {}  # track_id: {start_time, last_seen, duration}
#         MIN_TIME_PER_PERSON = 0.6  # 1 minute in seconds

# # ===================== FACE CROP + SCRFD ========================
 
#         for track in tracks:
#             x1, y1, x2, y2 ,track_id = map(int, track[:5])

           
#             now = time.time()
#             if track_id not in track_data:
#                 track_data[track_id] = {'start_time': now, 'last_seen': now}
#             else:
#                 track_data[track_id]['last_seen'] = now

#             duration = track_data[track_id]['last_seen'] - track_data[track_id]['start_time']

            
#             # ==============================================
#             # Match detection confidence and class (you can skip this if tracker handles filtering)
#             for det in dets:
#                 dx1, dy1, dx2, dy2, conf, cls = det
#                 if conf < 0.7 or int(cls) != 0:
#                     continue
#                 if abs(dx1 - x1) < 10 and abs(dy1 - y1) < 10 and abs(dx2 - x2) < 10 and abs(dy2 - y2) < 10:
#                     break
#             else:
#                 continue  # No matching detection found

# #             person_crop = frame[y1:y2, x1:x2]
# #             if person_crop.size == 0:
# #                 continue

# #             # === SCRFD Inference ===
# #             try:
# #                 input_tensor = preprocess_scrfd(person_crop)
# #                 ort_inputs = {scrfd_session.get_inputs()[0].name: input_tensor}
# #                 ort_outputs = scrfd_session.run(None, ort_inputs)
# #                 original_size = person_crop.shape[:2]
# #                 faces = postprocess_scrfd(ort_outputs, original_size)
# #             except Exception as e:
# #                 print(f"[SCRFD Error] {e}")
# #                 continue

# #             if not faces:
# #                 continue

# #             best_face = max(faces, key=lambda x: x[4])
# #             fx1, fy1, fx2, fy2, fconf = best_face

# #             margin_x = int((fx2 - fx1) * 0.25)
# #             margin_y = int((fy2 - fy1) * 0.25)

# #             h, w = person_crop.shape[:2]
# #             pfx1 = max(fx1 - margin_x, 0)
# #             pfy1 = max(fy1 - margin_y, 0)
# #             pfx2 = min(fx2 + margin_x, w)
# #             pfy2 = min(fy2 + margin_y, h)

# #             face_crop = person_crop[pfy1:pfy2, pfx1:pfx2]
# #             if face_crop.size == 0:
# #                 continue
            
# #  # ==============implementing a time calculation for person ============

           
# #             quality_score = assess_face_quality_faceqnet(face_crop)
# #             # if quality_score < 0.50:
# #             #     print("(quality)" ,quality_score)
# #             #     continue
            
# #             timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
# #             save_path = Path(opt.project) / opt.name / 'faces'
# #             save_path.mkdir(parents=True, exist_ok=True)
# #             filename = f"face_f{frame_id}__id{track_id}__duration{duration}.jpg"
# #             full_path = str(save_path / filename)
# #             print(f"[SAVE] {full_path} | Quality: {quality_score:.2f}")
# #             cv2.imwrite(full_path, face_crop)
# #             json_log_path = save_path / "face_log.json"
# # # ======================== update embeddings & recognition ==========================
            
# # # === Create JSON record ===
# #             log_entry = {
# #                 "timestamp": timestamp,
# #                 "frame_id": int(frame_id),
# #                 "track_id": int(track_id),
# #                 "duration_seconds": float(duration),
# #                 "quality_score": float(quality_score),
# #                 "file": filename
# #             }


# #             # === Append to existing JSON or create new ===
# #             if json_log_path.exists():
# #                 with open(json_log_path, "r") as f:
# #                     data = json.load(f)
# #             else:
# #                 data = []

# #             data.append(log_entry)

# #             with open(json_log_path, "w") as f:
# #                 json.dump(data, f, indent=4)
            
#             # update_embeddings(DATASET_FOLDER, EMBEDDINGS_FILE, LABELS_FILE, PROCESSED_FILE)
            
#             # recognize_and_move_faces(input_folder=INPUT_FOLDER, output_folder=OUTPUT_FOLDER, dataset_folder=DATASET_FOLDER, embeddings_file=EMBEDDINGS_FILE)

# # === VISUALIZATION ====================================================
#         if opt.show:
#             for track in tracks:
#                 # track = get_Tracker_id(track_raw)
#                 x1, y1, x2, y2 ,track_id= map(int, track[:5])
#                 duration = 0.0
#                 if track_id in track_data:
#                     duration = now - track_data[track_id]['start_time']
#                 cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)
#                 cv2.putText(frame, f'ID {track_id} :TIME :', (x1, y1 - 10),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

#             cv2.imshow("frame", frame)
#             if cv2.waitKey(1) == ord('q'):
#                 break

#     cv2.destroyAllWindows()


# # =====================================================================
# def parse_opt():
#     import shutil
#     # source_image = "F:/yolov8_tracking/FTP_SERVER/uploads/uploads.jpg"
#     # temp_image = "F:/yolov8_tracking/FTP_SERVER/uploads/temp.jpg"

#     # shutil.copyfile(source_image, temp_image)
#     # frame = cv2.imread(temp_image)
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--yolo-model', type=str, default='/home/quadro/boxmot/src/weights/shoplifting_wights.pt')
#     parser.add_argument('--reid-model', type=Path, default='/home/quadro/boxmot/src/weights/mobilenetv2_x1_4_dukemtmcreid.pt')
#     parser.add_argument('--tracking-method', type=str, default='deepocsort')
#     parser.add_argument('--source', type=str, default="0")
#     parser.add_argument('--imgsz', type=int, default=960)
#     parser.add_argument('--conf', type=float, default=0.4)
#     parser.add_argument('--iou', type=float, default=0.15)
#     parser.add_argument('--device', type=str, default='cuda:0')
#     parser.add_argument('--classes', nargs='+', type=int)
#     parser.add_argument('--show', action='store_true')
#     parser.add_argument('--save', action='store_true')
#     parser.add_argument('--save-txt', action='store_true')
#     parser.add_argument('--project', type=Path, default=ROOT / 'runs' / 'track')
#     parser.add_argument('--name', type=str, default='exp')
#     parser.add_argument('--exist-ok', action='store_true')
#     parser.add_argument('--half', action='store_true')
#     return parser.parse_args()


# if __name__ == "__main__":
#     opt = parse_opt()
#     run(opt)


# # python examples/track.py --show "" showing for cv2.imshow""
# # python examples/track.py --yolo-model yolov8n -- change the model 
# # $ python examples/track.py --tracking-method deepocsort
#                                             #  strongsort
#                                             #  ocsort
#                                             #  bytetrack
#                                             #  botsort
# # python track.py --source F:\yolov8_tracking\inputs\6387-191695740_tiny.mp4 --show
# # python track.py --source F:\yolov8_tracking\inputs\6387-191695740_tiny.mp4 --show --save --save-txt --project F:\yolov8_tracking\outputs --name tracking1 --exist-ok
                                            
# #  python track.py --source F:\yolov8_tracking\inputs\6387-191695740_tiny.mp4  --reid-model  lmbn_n_cuhk03_d.pt --show  
# #  python examples/track.py  --source F:\yolov8_tracking\inputs\6387-191695740_tiny.mp4 --classes 0 --yolo-model yolov8m --show
# import os
# import cv2
# import imutils
# import numpy as np
# from datetime import datetime
# from ultralytics import YOLO

# # === PARAMETERS ===
# WIDTH = 640
# start_status = "Loading..."
# shoplifting_status = "Shoplifting"
# not_shoplifting_status = "Normal"
# cls0_rect_color = (0, 255, 255)  # Not Shoplifting
# cls1_rect_color = (0, 255, 0)    # Shoplifting
# conf_color = (255, 255, 0)
# status_color = (0, 0, 255)
# frame_name = "Fusion Theft Detection"
# quit_key = 'q'
# input_path = "/home/quadro/boxmot/inputs/input1.mp4"
# output_path = "res/output_shoplifting2.avi"

# # === HELPER FUNCTIONS ===
# def draw_text_with_background(img, text, pos, font, font_scale, text_color, bg_color):
#     font_thickness = 2
#     text_size = cv2.getTextSize(text, font, font_scale, font_thickness)[0]
#     text_w, text_h = text_size
#     padding = 5
#     cv2.rectangle(img, 
#                  (pos[0] - padding, pos[1] - text_h - padding),
#                  (pos[0] + text_w + padding, pos[1] + padding),
#                  bg_color, -1)
#     cv2.putText(img, text, pos, font, font_scale, text_color, font_thickness)

# def add_header(frame, person_count, alert=False):
#     header_height = 100
#     header = np.zeros((header_height, frame.shape[1], 3), dtype=np.uint8)

#     timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#     cv2.putText(header, timestamp, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

#     count_text = f"Persons Detected: {person_count}"
#     cv2.putText(header, count_text, (frame.shape[1] - 250, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

#     if alert:
#         cv2.rectangle(header, (0, 40), (frame.shape[1], 100), (0, 0, 255), -1)
#         alert_text = "!!! SHOPLIFTING ALERT !!!"
#         text_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_DUPLEX, 1.2, 3)[0]
#         x = (frame.shape[1] - text_size[0]) // 2
#         y = 85
#         cv2.putText(header, alert_text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 3)

#     return np.vstack([header, frame])

# # === MODEL ===
# mymodel = YOLO("/home/quadro/boxmot/src/weights/shoplifting_wights.pt")
# print(mymodel.names)
# # === PROCESS VIDEO ===
# cap = cv2.VideoCapture(input_path)
# writer = None
# output_size = None  # To store final frame size after adding header

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     frame = imutils.resize(frame, width=WIDTH)
#     result = mymodel.predict(frame, save=False)
#     cc_data = result[0].boxes.data.cpu().numpy()

#     person_count = len(cc_data)
#     shoplifting_found = False
#     status = start_status

#     if person_count > 0:
#         xywh = result[0].boxes.xywh.cpu().numpy().astype("int32")
#         xyxy = result[0].boxes.xyxy.cpu().numpy().astype("int32")

#         for (x1, y1, _, _), (_, _, w, h), (_, _, _, _, conf, clas) in zip(xyxy, xywh, cc_data):
#             if clas == 1 and conf > 0.25:
#                 shoplifting_found = True
#                 cv2.rectangle(frame, (x1, y1), (x1 + w, y1 + h), cls1_rect_color, 3)
#                 l = 30
#                 for dx, dy in [(0, 0), (w, 0), (0, h), (w, h)]:
#                     px, py = x1 + dx, y1 + dy
#                     cv2.line(frame, (px, py), (px + (-l if dx else l), py), cls1_rect_color, 4)
#                     cv2.line(frame, (px, py), (px, py + (-l if dy else l)), cls1_rect_color, 4)
#                 x = x1 + w // 2
#                 cv2.circle(frame, (x, y1), 10, (0, 0, 255), 12)
#                 draw_text_with_background(frame, f"Conf: {round(conf*100)}%", (x1 + 5, y1 - 10),
#                                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), (0, 0, 180))
#                 status = shoplifting_status
#             elif clas == 0 and conf > 0.25:
#                 cv2.rectangle(frame, (x1, y1), (x1 + w, y1 + h), cls0_rect_color, 2)
#                 draw_text_with_background(frame, f"Conf: {round(conf*100)}%", (x1 + 5, y1 - 10),
#                                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), (0, 120, 0))
#                 status = not_shoplifting_status

#     draw_text_with_background(frame, status, (10, 40),
#                               cv2.FONT_HERSHEY_SIMPLEX, 0.9,
#                               (255, 255, 255), (0, 0, 180 if shoplifting_found else 120))

#     frame_with_header = add_header(frame, person_count, alert=shoplifting_found)

#     # Ensure consistent size for writer and display
#     if writer is None:
#         h, w = frame_with_header.shape[:2]
#         output_size = (w, h)
#         fourcc = cv2.VideoWriter_fourcc(*"MJPG")
#         writer = cv2.VideoWriter(output_path, fourcc, 25, output_size)

#     # Resize to output size if needed
#     if frame_with_header.shape[:2] != (output_size[1], output_size[0]):
#         frame_with_header = cv2.resize(frame_with_header, output_size)
    
#     writer.write(frame_with_header)
#     # cv2.imshow(frame_name, frame_with_header)

#     if cv2.waitKey(1) & 0xFF == ord(quit_key):
#         break

# cap.release()
# if writer is not None:
#     writer.release()
# cv2.destroyAllWindows()
from ultralytics import YOLO 

model = YOLO("yolov8n.pt")
print(model.names)