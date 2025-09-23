import time
import queue
import numpy as np
from collections import defaultdict, deque
from config import FRAME_W, FRAME_H

# Per-stream queues for sending batches
frame_queues = defaultdict(lambda: queue.Queue(maxsize=500))
# Global queue for sending batches across streams
global_frame_queue = queue.Queue(maxsize=500)

def global_batch_collector(global_batch_size=10):  # Align with TRT profile max batch 10
    timing_stats = {'total_batches': 0, 'total_time': 0.0}
    last_debug_time = time.time()

    while True:
        batch_start_time = time.time()
        collected = []
        seen_streams = set()

        # Latency budget for building one global mini-batch
        latency_budget = 0.02  # 20 ms
        per_stream_cap = 2     # Max items per stream in one batch
        per_stream_counts = {}

        # Round-robin over streams for fairness
        streams = list(frame_queues.items())
        idx = 0
        while len(collected) < global_batch_size and (time.time() - batch_start_time) < latency_budget and streams:
            stream_id, fq = streams[idx % len(streams)]
            idx += 1

            # Enforce per-stream cap
            if per_stream_counts.get(stream_id, 0) >= per_stream_cap:
                continue

            # Prefer the latest frame if multiple queued (drop stale)
            try:
                # Non-blocking drain to the latest
                last_item = None
                while True:
                    try:
                        item = fq.get_nowait()
                        last_item = item
                    except queue.Empty:
                        break
                if last_item is None:
                    # If empty, do a very short blocking wait
                    timestamp, frame_data = fq.get(timeout=0.001)
                else:
                    timestamp, frame_data = last_item

                collected.append((stream_id, timestamp, frame_data))
                per_stream_counts[stream_id] = per_stream_counts.get(stream_id, 0) + 1
                seen_streams.add(stream_id)
            except queue.Empty:
                continue

        # Debug logging every 5 seconds
        current_time = time.time()
        if current_time - last_debug_time > 5.0:
            # print(f"[DEBUG] Global batch collector - Queue sizes: Global={global_frame_queue.qsize()}, Streams={[f'{k}:{v.qsize()}' for k,v in frame_queues.items()]}")
            # print(f"[DEBUG] Last batch stats: collected={len(collected)} frames from {len(seen_streams)} streams")
            last_debug_time = current_time

        # Send collected frames to global queue immediately if we have any
        if collected:
            try:
                queue_start = time.time()
                global_frame_queue.put_nowait(collected)
                queue_time = time.time() - queue_start
                batch_time = time.time() - batch_start_time
                timing_stats['total_batches'] += 1
                timing_stats['total_time'] += batch_time
                fps = len(collected) / batch_time if batch_time > 0 else 0
                if timing_stats['total_batches'] % 10 == 0:
                    avg_batch_time = timing_stats['total_time'] / timing_stats['total_batches']
                    pass
            except queue.Full:
                try:
                    # Drop multiple old batches to make room
                    while global_frame_queue.qsize() > 50:  # Keep queue at reasonable size
                        try:
                            global_frame_queue.get_nowait()
                        except queue.Empty:
                            break
                    global_frame_queue.put_nowait(collected)
                except queue.Full:
                    print(f"[GLOBAL_BATCH_DEBUG] Global queue still full after cleanup, skipping batch")
                    continue
        else:
            time.sleep(0.0005)  # Reduced sleep to keep up with input

        elapsed = time.time() - batch_start_time
        if elapsed < 0.002:  # Reduced minimum cycle time for faster response
            time.sleep(0.002 - elapsed)

def get_dynamic_batch(q, max_batch_size=10, timeout=0.02):  # Align with TRT profile max batch 10
    batch = []
    start_time = time.time()
    while len(batch) < max_batch_size:
        remaining = timeout - (time.time() - start_time)
        if remaining <= 0:
            break
        try:
            # Prefer non-blocking drain of lists (mini-batches) for speed
            try:
                item = q.get_nowait()
            except queue.Empty:
                item = q.get(timeout=min(remaining, 0.005))
            if isinstance(item, list):
                # Keep only the most recent items if the list is too large
                if len(item) > max_batch_size:
                    item = item[-max_batch_size:]
                batch.extend(item)
            else:
                batch.append(item)
        except queue.Empty:
            break
        except Exception as e:
            print(f"[GET_BATCH] Unexpected error: {e}")
            break
    batch_time = time.time() - start_time
    if batch:  # Only log when we actually get items
        return batch

def frame_processor(shared_queue, stop_event):
    frame_stats = {}
    timing_stats = defaultdict(lambda: {'total_frames': 0, 'total_time': 0.0})

    def update_stats(stream_id, status):
        if stream_id not in frame_stats:
            frame_stats[stream_id] = {
                'total': 0, 'invalid_type': 0, 'invalid_size': 0,
                'queue_full': 0, 'success': 0, 'invalid_timestamp': 0
            }
        frame_stats[stream_id][status] += 1
        frame_stats[stream_id]['total'] += 1

        if frame_stats[stream_id]['total'] % 100 == 0:
            stats = frame_stats[stream_id]
            avg_frame_time = timing_stats[stream_id]['total_time'] / timing_stats[stream_id]['total_frames'] if timing_stats[stream_id]['total_frames'] > 0 else 0
            

    while not stop_event.is_set():
        try:
            current_time = time.time()
            if 'last_queue_log' not in frame_stats or (current_time - frame_stats['last_queue_log']) > 5.0:
                frame_stats['last_queue_log'] = current_time

            try:
                start_time = time.time()
                # Reduced timeout for faster response
                item = shared_queue.get(timeout=0.0005)  # Reduced from 0.001s to 0.0005s
                if not isinstance(item, tuple) or len(item) != 3:
                    continue

                stream_id, timestamp, frame_data = item
                timing_stats[stream_id]['total_frames'] += 1

                if not isinstance(timestamp, (int, float)) or timestamp <= 0:
                    update_stats(stream_id, 'invalid_timestamp')
                    continue

                if isinstance(frame_data, bytes):
                    if len(frame_data) != FRAME_W * FRAME_H * 3:
                        update_stats(stream_id, 'invalid_size')
                        continue
                    frame_data = np.frombuffer(frame_data, np.uint8).reshape((FRAME_H, FRAME_W, 3))

                if not isinstance(frame_data, np.ndarray):
                    update_stats(stream_id, 'invalid_type')
                    continue

                if stream_id not in frame_queues:
                    frame_queues[stream_id] = queue.Queue(maxsize=500)

                frame_item = (timestamp, frame_data)
                try:
                    queue_start = time.time()
                    frame_queues[stream_id].put_nowait(frame_item)
                    queue_time = time.time() - queue_start
                    update_stats(stream_id, 'success')
                    processing_time = time.time() - start_time
                    timing_stats[stream_id]['total_time'] += processing_time
                    
                    # Note: Main video broadcast is handled by video_frame_distributor in main.py
                    # Only log every 100 frames to reduce noise
                   
                except queue.Full:
                    update_stats(stream_id, 'queue_full')

            except queue.Empty:
                continue

        except Exception as e:
            time.sleep(0.0005)  # Reduced sleep on error

