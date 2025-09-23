import json
from pathlib import Path


FRAME_W, FRAME_H = 1280, 720
BATCH_SIZE = 5
PATCHES_PER_FRAME = 5


SETTINGS_FILE = Path("/home/quadro/boxmot/stream_settings.json")
# def get_camera_sources():
#     return {
#         "cam1": "rtsp://admin:Admin@123@121.200.48.187:554/live",
#         # "cam2": "rtsp://admin:skt@1234@163.47.211.117:555/live",
#         "cam3": "rtsp://admin:Admin@123@121.200.50.147:554/live",
#         "cam4": "rtsp://admin:Admin@123@103.110.239.201:560/live",
#         "cam5": "rtsp://admin:Admin@123@103.110.239.201:561/live"
#     }


def get_camera_sources():
    """
    Reads stream settings from a JSON file and returns a dict of stream_id -> rtsp_url.
    Expected JSON format:
    {
        "cam1": "rtsp://user:pass@ip:port/stream",
        "cam2": "rtsp://..."
    }
    """
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, "r") as f:
                data = json.load(f)
                return {k: v for k, v in data.items() if v.startswith("rtsp://")}
        except Exception as e:
            print(f"[ERROR] Failed to read {SETTINGS_FILE}: {e}")
            return {}
    else:
        print(f"[WARNING] {SETTINGS_FILE} not found. No camera sources loaded.")
        return {}

