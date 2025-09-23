import subprocess, threading, time, queue,signal
import numpy as np
from config import FRAME_W, FRAME_H
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ffmpeg_reader")

shared_queue = queue.Queue(maxsize=100)
stop_flag = threading.Event()  # Optionally, add a stop flag for future enhancements

def ffmpeg_reader(rtsp_url, stream_id):
    frame_size = FRAME_W * FRAME_H * 3
    frame_interval = 0.2
    last_frame_time = 0
    retry_delay = 10
    max_stall_time = 10  # seconds


    while True:
            logger.info(f"[{stream_id}] Starting FFmpeg reader")
            try:
                process = subprocess.Popen([
                    'ffmpeg', '-rtsp_transport', 'tcp', '-i', rtsp_url,
                    '-timeout', '5000000', '-flags', 'low_delay',
                    '-fflags', 'nobuffer', '-flags2', 'fast',
                    '-an', '-sn', '-vf', f'scale={FRAME_W}:{FRAME_H}',
                    '-pix_fmt', 'bgr24', '-vcodec', 'rawvideo', '-f', 'rawvideo', '-'
                ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**8)

                start_time = time.time()
                while True:
                    raw = process.stdout.read(frame_size)

                    if not raw or len(raw) != frame_size:
                        logger.warning(f"[{stream_id}] Incomplete frame or no data received. Restarting FFmpeg.")
                        break

                    now = time.time()
                    if now - last_frame_time < frame_interval:
                        continue
                    last_frame_time = now

                    try:
                        shared_queue.put_nowait((stream_id, now, raw))
                    except queue.Full:
                        logger.warning(f"[{stream_id}] Shared queue is full. Dropping frame.")

                    # Check for stall
                    if now - start_time > max_stall_time and not raw:
                        logger.warning(f"[{stream_id}] FFmpeg seems stalled. Restarting.")
                        break

            except Exception as e:
                logger.error(f"[{stream_id}] FFmpeg crashed: {e}")
            finally:
                if process:
                    try:
                        process.terminate()
                        process.wait(timeout=2)
                    except Exception:
                        try:
                            os.kill(process.pid, signal.SIGKILL)
                        except Exception:
                            pass
                logger.info(f"[{stream_id}] Restarting FFmpeg in {retry_delay} seconds...")
                time.sleep(retry_delay)