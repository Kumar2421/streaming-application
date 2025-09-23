import subprocess, threading, time, queue,signal
import numpy as np
from config import FRAME_W, FRAME_H
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ffmpeg_reader")

shared_queue = queue.Queue(maxsize=100)
stop_flag = threading.Event()  # Optionally, add a stop flag for future enhancements

# def ffmpeg_reader(rtsp_url, stream_id):
#     frame_size = FRAME_W * FRAME_H * 3
#     frame_interval = 0.01
#     last_frame_time = 0
#     retry_delay = 10
#     max_stall_time = 10  # seconds


#     while True:
#             logger.info(f"[{stream_id}] Starting FFmpeg reader")
#             try:
#                 process = subprocess.Popen([
#                     "ffmpeg",
#                     "-loglevel", "error",  # Reduced verbosity for better performance
#                     "-rtsp_transport", "tcp",
#                     "-fflags", "nobuffer",
#                     "-flags", "low_delay",
#                     "-i", rtsp_url,
#                     "-f", "image2pipe",
#                     "-pix_fmt", "bgr24",
#                     "-vcodec", "rawvideo",
#                     '-vf', f'scale=in_range=full:out_range=full,scale={FRAME_W}:{FRAME_H}',
#                     "-an", "-sn",
#                     "-"
#                 ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**8)

#                 start_time = time.time()
#                 while True:
#                     raw = process.stdout.read(frame_size)

#                     if not raw or len(raw) != frame_size:
#                         logger.warning(f"[{stream_id}] Incomplete frame or no data received. Restarting FFmpeg.")
#                         break

#                     now = time.time()
#                     if now - last_frame_time < frame_interval:
#                         continue
#                     last_frame_time = now

#                     try:
#                         shared_queue.put_nowait((stream_id, now, raw))
#                     except queue.Full:
#                         logger.warning(f"[{stream_id}] Shared queue is full. Dropping frame.")

#                     # Check for stall
#                     if now - start_time > max_stall_time and not raw:
#                         logger.warning(f"[{stream_id}] FFmpeg seems stalled. Restarting.")
#                         break

#             except Exception as e:
#                 logger.error(f"[{stream_id}] FFmpeg crashed: {e}")
#             finally:
#                 if process:
#                     try:
#                         process.terminate()
#                         process.wait(timeout=2)
#                     except Exception:
#                         try:
#                             os.kill(process.pid, signal.SIGKILL)
#                         except Exception:
#                             pass
#                 logger.info(f"[{stream_id}] Restarting FFmpeg in {retry_delay} seconds...")
#                 time.sleep(retry_delay)
import gi
import time
import numpy as np
import queue
import logging
import os
import sys
from gi.repository import GstRtsp
gi.require_version('Gst', '1.0')
gi.require_version('GstBase', '1.0')
from gi.repository import Gst, GLib

# Constants
FRAME_W, FRAME_H = 640, 480
MAX_STALL_TIME = 10  # seconds
RETRY_DELAY = 5
FRAME_INTERVAL = 0.01
shared_queue = queue.Queue(maxsize=100)


def gstreamer_reader(rtsp_url, stream_id):
    """Enhanced GStreamer reader supporting RTSP, video files, and HTTP streams."""
    # Enable GStreamer debug logs when needed
    # os.environ['GST_DEBUG'] = '*:2'
    # sys.stderr = open(os.devnull, 'w')

    Gst.init(None)

    logger = logging.getLogger("GStreamerReader")
    logging.basicConfig(level=logging.INFO)
    
    print(f"[DEBUG] GStreamer reader starting for {stream_id}: {rtsp_url}")
    print(f"[DEBUG] Stream URL type: {type(rtsp_url)}, length: {len(rtsp_url) if rtsp_url else 0}")

    while True:
        logger.info(f"[{stream_id}] Starting GStreamer reader for: {rtsp_url}")

        # Build pipeline
        pipeline = Gst.Pipeline.new(f"pipeline_{stream_id}")

        # Determine source type and create appropriate element
        print(f"[DEBUG] Creating GStreamer source for {stream_id}: {rtsp_url}")
        
        if rtsp_url.startswith('rtsp://'):
            print(f"[DEBUG] Creating RTSP source for {stream_id}")
            source = Gst.ElementFactory.make("rtspsrc", f"rtspsrc_{stream_id}")
            if source:
                source.set_property("location", rtsp_url)
                source.set_property("latency", 300)
                source.set_property("protocols", GstRtsp.RTSPLowerTrans.TCP)
                source.set_property("do-retransmission", False)
                print(f"[DEBUG] RTSP source configured for {stream_id}")
        elif rtsp_url.startswith('file://') or rtsp_url.endswith(('.mp4', '.avi', '.mkv', '.mov')):
            print(f"[DEBUG] Creating file source for {stream_id}")
            source = Gst.ElementFactory.make("filesrc", f"filesrc_{stream_id}")
            if source:
                file_path = rtsp_url.replace('file://', '') if rtsp_url.startswith('file://') else rtsp_url
                # Ensure absolute path for video files
                if not os.path.isabs(file_path):
                    file_path = os.path.abspath(file_path)
                
                # Check if file exists
                if not os.path.exists(file_path):
                    logger.error(f"[{stream_id}] Video file not found: {file_path}")
                    print(f"[DEBUG] File not found for {stream_id}: {file_path}")
                    time.sleep(RETRY_DELAY)
                    continue
                    
                logger.info(f"[{stream_id}] Using video file: {file_path}")
                print(f"[DEBUG] File source configured for {stream_id}: {file_path}")
                source.set_property("location", file_path)
        elif rtsp_url.startswith(('http://', 'https://')):
            print(f"[DEBUG] Creating HTTP source for {stream_id}")
            source = Gst.ElementFactory.make("souphttpsrc", f"httpsrc_{stream_id}")
            if source:
                source.set_property("location", rtsp_url)
                print(f"[DEBUG] HTTP source configured for {stream_id}")
        else:
            # Default to RTSP for unknown protocols
            print(f"[DEBUG] Unknown protocol, defaulting to RTSP for {stream_id}")
            source = Gst.ElementFactory.make("rtspsrc", f"rtspsrc_{stream_id}")
            if source:
                source.set_property("location", rtsp_url)
                source.set_property("latency", 300)
                source.set_property("protocols", GstRtsp.RTSPLowerTrans.UDP | GstRtsp.RTSPLowerTrans.TCP)
                source.set_property("do-retransmission", False)

        decodebin = Gst.ElementFactory.make("decodebin", f"decodebin_{stream_id}")
        videoconvert = Gst.ElementFactory.make("videoconvert", None)
        videoscale = Gst.ElementFactory.make("videoscale", None)
        capsfilter = Gst.ElementFactory.make("capsfilter", None)
        appsink = Gst.ElementFactory.make("appsink", "sink")

        if not all([source, decodebin, videoconvert, videoscale, capsfilter, appsink]):
            logger.error(f"[{stream_id}] Failed to create pipeline element(s)")
            time.sleep(RETRY_DELAY)
            continue

        caps = Gst.Caps.from_string(
            f"video/x-raw,format=BGR,width={FRAME_W},height={FRAME_H}"
        )
        capsfilter.set_property("caps", caps)

        appsink.set_property("emit-signals", True)
        appsink.set_property("sync", False)
        appsink.set_property("max-buffers", 1)
        appsink.set_property("drop", True)

        # Add elements to pipeline
        for elem in [source, decodebin, videoconvert, videoscale, capsfilter, appsink]:
            pipeline.add(elem)

        # Link static parts
        videoconvert.link(videoscale)
        videoscale.link(capsfilter)
        capsfilter.link(appsink)

        # Dynamic pad linking
        def on_source_pad_added(src, pad):
            print(f"[DEBUG] Source pad added for {stream_id}")
            logger.info(f"[{stream_id}] Linking source → decodebin")
            sinkpad = decodebin.get_static_pad("sink")
            if sinkpad and not sinkpad.is_linked():
                result = pad.link(sinkpad)
                if result == Gst.PadLinkReturn.OK:
                    print(f"[DEBUG] Successfully linked source to decodebin for {stream_id}")
                else:
                    print(f"[DEBUG] Failed to link source to decodebin for {stream_id}: {result}")

        def on_decodebin_pad_added(dbin, pad):
            caps = pad.query_caps(None)
            structure = caps.get_structure(0)
            structure_name = structure.get_name() if structure else "unknown"
            print(f"[DEBUG] Decodebin pad added for {stream_id}: {structure_name}")
            logger.info(f"[{stream_id}] Decodebin pad: {structure_name}")
            
            if structure and structure_name.startswith("video/"):
                sinkpad = videoconvert.get_static_pad("sink")
                if sinkpad and not sinkpad.is_linked():
                    result = pad.link(sinkpad)
                    if result == Gst.PadLinkReturn.OK:
                        print(f"[DEBUG] Successfully linked decodebin to videoconvert for {stream_id}")
                        logger.info(f"[{stream_id}] Linked decodebin → videoconvert")
                    else:
                        print(f"[DEBUG] Failed to link decodebin to videoconvert for {stream_id}: {result}")

        if rtsp_url.startswith('rtsp://'):
            print(f"[DEBUG] Setting up RTSP dynamic linking for {stream_id}")
            source.connect("pad-added", on_source_pad_added)
        elif rtsp_url.startswith('file://') or rtsp_url.endswith(('.mp4', '.avi', '.mkv', '.mov')):
            print(f"[DEBUG] Setting up file source direct linking for {stream_id}")
            # For file sources, link directly
            result = source.link(decodebin)
            if result:
                print(f"[DEBUG] Successfully linked filesrc to decodebin for {stream_id}")
            else:
                print(f"[DEBUG] Failed to link filesrc to decodebin for {stream_id}")
        elif rtsp_url.startswith(('http://', 'https://')):
            print(f"[DEBUG] Setting up HTTP source direct linking for {stream_id}")
            result = source.link(decodebin)
            if result:
                print(f"[DEBUG] Successfully linked HTTP source to decodebin for {stream_id}")
            else:
                print(f"[DEBUG] Failed to link HTTP source to decodebin for {stream_id}")
        else:
            print(f"[DEBUG] Setting up default RTSP dynamic linking for {stream_id}")
            source.connect("pad-added", on_source_pad_added)

        decodebin.connect("pad-added", on_decodebin_pad_added)

        # Frame handling
        last_frame_time = 0
        last_valid_frame = time.time()

        frame_count = 0
        def on_new_sample(sink):
            nonlocal last_frame_time, last_valid_frame, frame_count
            sample = sink.emit("pull-sample")
            if not sample:
                return Gst.FlowReturn.OK

            buf = sample.get_buffer()
            caps = sample.get_caps()
            height = caps.get_structure(0).get_value("height")
            width = caps.get_structure(0).get_value("width")

            success, map_info = buf.map(Gst.MapFlags.READ)
            if success:
                frame = np.frombuffer(map_info.data, dtype=np.uint8).reshape(
                    (height, width, 3)
                )
                now = time.time()
                if now - last_frame_time >= FRAME_INTERVAL:
                    last_frame_time = now
                    frame_count += 1
                    try:
                        shared_queue.put_nowait((stream_id, now, frame))
                        if frame_count % 50 == 1:  # Log every 50th frame
                            print(f"[DEBUG] Frame #{frame_count} queued for {stream_id}: {frame.shape}, queue size: {shared_queue.qsize()}")
                    except queue.Full:
                        print(f"[DEBUG] Shared queue full for {stream_id}, frame #{frame_count}")
                        logger.warning(f"[{stream_id}] Queue full. Dropping frame.")
                buf.unmap(map_info)
                last_valid_frame = now
            return Gst.FlowReturn.OK

        appsink.connect("new-sample", on_new_sample)

        # Bus handling
        def on_bus_message(bus, message):
            t = message.type
            if t == Gst.MessageType.ERROR:
                err, debug = message.parse_error()
                logger.error(f"[{stream_id}] GStreamer error: {err}, {debug}")
                print(f"[DEBUG] GStreamer error for {stream_id}: {err}, {debug}")
                loop.quit()
            elif t == Gst.MessageType.EOS:
                if rtsp_url.endswith(('.mp4', '.avi', '.mkv', '.mov')):
                    logger.info(f"[{stream_id}] Video file ended, restarting...")
                    print(f"[DEBUG] Video file EOS for {stream_id}, restarting pipeline...")
                    loop.quit()
                else:
                    logger.warning(f"[{stream_id}] End of stream")
                    print(f"[DEBUG] RTSP/HTTP EOS for {stream_id}, restarting pipeline...")
                    loop.quit()

        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", on_bus_message)

        # Run pipeline
        loop = GLib.MainLoop()
        pipeline.set_state(Gst.State.PLAYING)

        try:
            loop.run()
        except Exception as e:
            logger.error(f"[{stream_id}] Loop error: {e}")
        finally:
            pipeline.set_state(Gst.State.NULL)

        # Stall detection
        if time.time() - last_valid_frame > MAX_STALL_TIME:
            logger.warning(f"[{stream_id}] Stream stalled. Restarting in {RETRY_DELAY}s...")

        time.sleep(RETRY_DELAY)
