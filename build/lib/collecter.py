import time
import queue
import logging
from collections import defaultdict
import numpy as np
from rstp import shared_queue
from config import FRAME_W, FRAME_H, BATCH_SIZE

# Setup logging
logger = logging.getLogger("batch_collector")
logging.basicConfig(level=logging.INFO)

# Per-stream queues for sending batches
frame_queues = defaultdict(lambda: queue.Queue(maxsize=100))
global_batch_queue = queue.Queue(maxsize=500)

# Global queue for sending batches across streams
global_frame_queue = queue.Queue(maxsize=500)

def rtsp_batch_collector():
    patch_buckets = defaultdict(list)
    
    while True:
        drained = False
        stream_ids = []
        # Drain all available frames from shared_queue
        while not shared_queue.empty():
            try:
                stream_id, ts, raw = shared_queue.get_nowait()
                frame = np.frombuffer(raw, np.uint8).reshape(FRAME_H, FRAME_W, 3)
                patch_buckets[stream_id].append(frame)
                drained = True

                # If we collected enough patches for this stream
                if len(patch_buckets[stream_id]) >= BATCH_SIZE:
                    
                    batch = patch_buckets[stream_id][:BATCH_SIZE]
                    patch_buckets[stream_id] = patch_buckets[stream_id][BATCH_SIZE:]

                    fq = frame_queues[stream_id]
                    if fq.full():
                        try:
                            fq.get_nowait()  # Drop oldest batch
                            logger.warning(f"[{stream_id}] Frame queue full. Oldest batch dropped.")
                        except queue.Empty:
                            pass
                    fq.put_nowait(batch)

            except Exception as e:
                logger.error(f"[{stream_id}] BATCH ERROR: {e}")

        # If nothing drained, pause briefly to avoid CPU overload
        if not drained:
            time.sleep(0.01)

def global_batch_collector(global_batch_size=16):
    # print(f"[GlobalCollector] Starting with global batch size: ")
    while True:
        collected = []
        seen_streams = set()

        for stream_id, fq in list(frame_queues.items()):
            if len(collected) >= global_batch_size:
                break

            try:
                batch = fq.get_nowait()
                for frame in batch:
                    if len(collected) >= global_batch_size:
                        break
                    collected.append((stream_id, frame))
                    seen_streams.add(stream_id)
            except queue.Empty:
                continue

        if collected:
            try:
                global_frame_queue.put_nowait(collected)
                # logger.info(f"[GlobalCollector] Batched {len(collected)} frames from {len(seen_streams)} streams. Queue size: {global_frame_queue.qsize()}")
            except queue.Full:
                # Graceful frame dropping: remove oldest batch, insert new batch
                try:
                    dropped = global_frame_queue.get_nowait()
                    # logger.warning(f"[GlobalCollector] Global batch queue full, dropped oldest batch of size {len(dropped)} to insert new batch of size {len(collected)}")
                    global_frame_queue.put_nowait(collected)
                except queue.Empty:
                    logger.error(f"[GlobalCollector] Queue full but empty on get_nowait! This should not happen.")
        else:
            time.sleep(0.01)
