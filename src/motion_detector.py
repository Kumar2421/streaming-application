#!/usr/bin/env python3
"""
motion_test_improved.py
Improved motion detection demo:
 - MOG2 background subtractor with warm-up
 - Morphological filtering
 - Min changed-pixels threshold
 - Merge contours -> single bbox per frame
 - Tuning prints on-screen (changed pixels, FPS)
Usage:
    python motion_test_improved.py 0
    python motion_test_improved.py my_video.mp4
"""

import cv2
import time
import argparse
import numpy as np
from collections import defaultdict

class MotionDetector:
    def __init__(
        self,
        history=800,
        var_threshold=25,
        detect_shadows=True,
        min_area=1500,            # min contour area to consider (px)
        min_changed_pixels=2000,  # overall changed-pixel count threshold
        hold_frames=12,
        warmup_frames=120,        # frames during which background adapts faster
        post_warmup_lr=0.001,
        open_kernel=(3,3),
        close_kernel=(9,9),
        roi=None
    ):
        """
        :param history: MOG2 history
        :param var_threshold: MOG2 varThreshold (higher => less sensitive)
        :param detect_shadows: True to allow shadow marking by MOG2
        :param min_area: Minimum contour area (px) to include in bbox merging
        :param min_changed_pixels: Minimum non-zero pixels in mask to trigger motion
        :param hold_frames: Frames to keep gate open after motion
        :param warmup_frames: Number of frames for initial fast learning
        :param post_warmup_lr: small lr to keep adapting slowly after warmup
        :param open_kernel/close_kernel: morph kernel sizes (w,h)
        :param roi: optional (x,y,w,h) to mask detection area
        """
        self.fgbg = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=detect_shadows
        )
        self.min_area = min_area
        self.min_changed_pixels = min_changed_pixels
        self.hold_frames = hold_frames
        self.warmup_frames = warmup_frames
        self.post_warmup_lr = post_warmup_lr
        self.motion_counters = defaultdict(int)
        self.frame_counter = defaultdict(int)

        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, open_kernel)
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, close_kernel)

        self.roi_mask = None
        if roi:
            x, y, w, h = roi
            self.roi_rect = (x, y, w, h)
        else:
            self.roi_rect = None

    def _apply_roi(self, mask):
        if self.roi_rect is None:
            return mask
        x, y, w, h = self.roi_rect
        roi_mask = np.zeros_like(mask)
        cv2.rectangle(roi_mask, (x, y), (x + w, y + h), 255, -1)
        return cv2.bitwise_and(mask, roi_mask)

    def process_frame(self, stream_id, frame):
        """
        Process one frame for a given stream_id.
        Returns: gate_open (bool), bbox (x,y,w,h) or None, processed_mask (uint8), changed_pixels (int)
        """
        # incr frame count to control learning rate
        self.frame_counter[stream_id] += 1
        frame_no = self.frame_counter[stream_id]

        # learning rate behavior:
        # - during warmup: use default (fgbg.apply with lr = -1 to let MOG2 decide and adapt quicker)
        # - after warmup: use a tiny lr so background slowly adapts and stationary objects don't get absorbed quickly
        if frame_no < self.warmup_frames:
            learningRate = -1  # adaptive, lets model build quickly
        else:
            learningRate = self.post_warmup_lr

        # apply background subtractor
        mask = self.fgbg.apply(frame, learningRate=learningRate)

        # remove shadows if MOG2 is detecting them (shadows usually appear as 127)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

        # optional ROI
        mask = self._apply_roi(mask)

        # morphological filtering -> open (remove small noise) then close (fill holes)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel, iterations=1)

        changed_pixels = int(cv2.countNonZero(mask))

        # cheap global threshold on changed pixels to avoid tiny flickers
        if changed_pixels < self.min_changed_pixels:
            motion = False
            bbox = None
        else:
            # find contours and build a merged bbox of significant contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            x_min, y_min, x_max, y_max = None, None, None, None
            any_large = False
            for c in contours:
                a = cv2.contourArea(c)
                if a < self.min_area:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                if x_min is None:
                    x_min, y_min, x_max, y_max = x, y, x + w, y + h
                else:
                    x_min = min(x_min, x)
                    y_min = min(y_min, y)
                    x_max = max(x_max, x + w)
                    y_max = max(y_max, y + h)
                any_large = True

            if not any_large:
                motion = False
                bbox = None
            else:
                motion = True
                bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

        # update gate persistence counter
        if motion:
            self.motion_counters[stream_id] = self.hold_frames
        else:
            self.motion_counters[stream_id] = max(0, self.motion_counters[stream_id] - 1)

        gate_open = self.motion_counters[stream_id] > 0
        # If gate open but no bbox (we could keep last bbox) — for now bbox None if no current motion
        return gate_open, bbox, mask, changed_pixels

# ---------- Standalone test/demo ----------
def draw_overlay(frame, bbox, mask, changed_pix, fps, gate_open):
    h, w = frame.shape[:2]
    # show changed pixels and FPS
    text = f"Changed: {changed_pix}  FPS: {fps:.1f}"
    cv2.putText(frame, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    status = "MOTION" if gate_open else "IDLE"
    color_status = (0,255,0) if gate_open else (0,0,255)
    cv2.putText(frame, status, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color_status, 2)

    # draw merged bbox if present
    if bbox is not None:
        x, y, bw, bh = bbox
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), color_status, 2)

    # small mask preview in corner
    mh = int(h * 0.25)
    mw = int(w * 0.25)
    mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    mask_preview = cv2.resize(mask_rgb, (mw, mh))
    frame[0:mh, w-mw:w] = mask_preview
    return frame

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", default="rtsp://admin:nspira%4012@182.78.12.230:1024", help="0 for webcam or path to video")
    parser.add_argument("--min-area", type=int, default=1500, help="min contour area")
    parser.add_argument("--min-changed", type=int, default=2000, help="min changed pixels")
    parser.add_argument("--history", type=int, default=800)
    parser.add_argument("--var-thresh", type=int, default=25)
    parser.add_argument("--warmup", type=int, default=120)
    parser.add_argument("--hold", type=int, default=12)
    parser.add_argument("--roi", type=str, default=None, help="ROI as x,y,w,h (optional)")
    args = parser.parse_args()

    src = args.source
    # if src == "inputs/42923-434300950_tiny.mp4":
    #     src = 0

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print("Cannot open source:", src)
        return

    roi = None
    if args.roi:
        parts = [int(p) for p in args.roi.split(",")]
        if len(parts) == 4:
            roi = tuple(parts)

    detector = MotionDetector(
        history=args.history,
        var_threshold=args.var_thresh,
        detect_shadows=True,
        min_area=args.min_area,
        min_changed_pixels=args.min_changed,
        hold_frames=args.hold,
        warmup_frames=args.warmup,
        post_warmup_lr=0.001,
        open_kernel=(3,3),
        close_kernel=(9,9),
        roi=roi
    )

    last_time = time.time()
    fps = 0.0
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        t0 = time.time()
        gate_open, bbox, mask, changed_pixels = detector.process_frame("test", frame)
        t1 = time.time()

        # compute FPS smoothing
        dt = t1 - last_time
        last_time = t1
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0/dt)

        out = draw_overlay(frame, bbox, mask, changed_pixels, fps, gate_open)
        cv2.imshow("Motion Test Improved", out)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("u"):
            # quick interactive increase sensitivity (decrease varThreshold)
            print("Make detector more sensitive")
        # (you can add more interactive tuning keys if you want)

