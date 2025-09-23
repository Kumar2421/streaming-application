import cv2
import numpy as np
import onnxruntime as ort

scrfd_session = ort.InferenceSession("/home/quadro/boxmot/src/weights/scrfd_10g.onnx", providers=["CPUExecutionProvider"])


# ======================= SCRFD settings ==========================

SCRFD_INPUT_SIZE = (640, 640)
SCRFD_MEAN = [127.5, 127.5, 127.5]
SCRFD_STD = [128.0, 128.0, 128.0]

def postprocess_scrfd(outputs, original_size, conf_thresh=0.6, iou_thresh=0.4):
    strides = [8, 16, 32]
    cls_outputs = outputs[:3]
    bbox_outputs = outputs[3:6]

    all_boxes = []
    all_scores = []

    for idx, stride in enumerate(strides):
        cls_pred = cls_outputs[idx].squeeze()  # shape: (N,)
        bbox_pred = bbox_outputs[idx].squeeze(0)  # shape: (N, 4)

        if cls_pred.shape[0] != bbox_pred.shape[0]:
            print(f"[ERROR] cls_pred shape: {cls_pred.shape}, bbox_pred shape: {bbox_pred.shape}")
            continue

        mask = cls_pred > conf_thresh
        scores = cls_pred[mask]

        if scores.shape[0] == 0:
            continue

        bboxes = bbox_pred[mask]

        height, width = SCRFD_INPUT_SIZE
        fm_h, fm_w = height // stride, width // stride

        anchors = generate_anchors(fm_h, fm_w, stride, num_anchors=2)
        anchors = anchors[:cls_pred.shape[0]]
        anchors = anchors[mask]

        boxes = decode_bboxes(anchors, bboxes, stride)
        all_boxes.append(boxes)
        all_scores.append(scores)


    if not all_boxes:
        return []

    all_boxes = np.vstack(all_boxes)
    all_scores = np.hstack(all_scores)

    scale_x = original_size[1] / SCRFD_INPUT_SIZE[0]
    scale_y = original_size[0] / SCRFD_INPUT_SIZE[1]
    all_boxes[:, [0, 2]] *= scale_x
    all_boxes[:, [1, 3]] *= scale_y

    # Apply NMS
    indices = cv2.dnn.NMSBoxes(
        bboxes=all_boxes.tolist(),
        scores=all_scores.tolist(),
        score_threshold=conf_thresh,
        nms_threshold=iou_thresh
    )
    indices = np.array(indices).flatten() if len(indices) > 0 else []

    results = []
    for i in indices:
        x1, y1, x2, y2 = all_boxes[i].astype(int)
        score = all_scores[i]
        results.append([x1, y1, x2, y2, float(score)])

    return results



def generate_anchors(fm_h, fm_w, stride,num_anchors=2):
    shift_x = np.arange(0, fm_w) * stride
    shift_y = np.arange(0, fm_h) * stride
    shift_x, shift_y = np.meshgrid(shift_x, shift_y)
    base_anchors = np.stack([shift_x, shift_y], axis=-1).reshape(-1, 2)

    # Duplicate for multiple anchors
    anchors = np.repeat(base_anchors, num_anchors, axis=0)   # shape [N, 2]
    return anchors

def decode_bboxes(anchors, deltas, stride):
    x_center = anchors[:, 0] + deltas[:, 0] * stride
    y_center = anchors[:, 1] + deltas[:, 1] * stride
    w = np.exp(deltas[:, 2]) * stride
    h = np.exp(deltas[:, 3]) * stride

    x1 = x_center - w / 2
    y1 = y_center - h / 2
    x2 = x_center + w / 2
    y2 = y_center + h / 2

    boxes = np.stack([x1, y1, x2, y2], axis=-1)
    return boxes


def preprocess_scrfd(img):
    img_resized = cv2.resize(img, SCRFD_INPUT_SIZE)
    img_normalized = (img_resized - SCRFD_MEAN) / SCRFD_STD
    img_transposed = img_normalized.transpose(2, 0, 1)  # HWC to CHW
    img_input = np.expand_dims(img_transposed, axis=0).astype(np.float32)
    return img_input


def save_crop_with_face_check(frame, box, margin=10):
    x1, y1, x2, y2 = box
    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)
    x2 = min(frame.shape[1], x2 + margin)
    y2 = min(frame.shape[0], y2 + margin)
    crop = frame[y1:y2, x1:x2]

    # Run SCRFD face detection on the cropped body
    try:
        input_tensor = preprocess_scrfd(crop)
        ort_inputs = {scrfd_session.get_inputs()[0].name: input_tensor}
        ort_outputs = scrfd_session.run(None, ort_inputs)
        original_size = crop.shape[:2]
        faces = postprocess_scrfd(ort_outputs, original_size)
        if len(faces) > 0:
            return crop  # Valid face found in this crop
        else:
            return None  # No face detected; skip saving
    except Exception as e:
        print(f"[SCRFD ERROR] Face validation failed: {e}")
        return None
