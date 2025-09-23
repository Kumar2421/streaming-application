import json
from pathlib import Path


FRAME_W, FRAME_H = 640, 640
BATCH_SIZE = 10


SETTINGS_FILE = Path("/mnt/additional-disk/boxmot/stream_settings.json")


def get_camera_sources():

    if not SETTINGS_FILE.exists():
        print(f"[WARNING] {SETTINGS_FILE} not found. No camera sources loaded.")
        return {}
        
    try:
        with open(SETTINGS_FILE, "r") as f:
            data = json.load(f)
            
            # Check if sources are under 'streams' key
            if 'streams' in data and isinstance(data['streams'], dict):
                # Return all valid stream URLs (not just RTSP)
                valid_streams = {}
                for k, v in data['streams'].items():
                    if isinstance(v, str) and v.strip():
                        # Accept RTSP, HTTP, video files, or file:// protocols
                        if (v.startswith(("rtsp://", "http://", "https://", "rtmp://", "file://")) or 
                            v.endswith(('.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv')) or
                            '/' in v):  # Local file path
                            valid_streams[k] = v
                            print(f"[DEBUG] Added stream {k}: {v}")
                        else:
                            print(f"[DEBUG] Skipped invalid stream {k}: {v}")
                return valid_streams
            # Fallback to direct keys
            else:
                valid_streams = {}
                for k, v in data.items():
                    if isinstance(v, str) and v.strip():
                        if (v.startswith(("rtsp://", "http://", "https://", "rtmp://", "file://")) or 
                            v.endswith(('.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv')) or
                            '/' in v):
                            valid_streams[k] = v
                            print(f"[DEBUG] Added fallback stream {k}: {v}")
                return valid_streams
                
    except json.JSONDecodeError as e:
        print(f"[ERROR] Invalid JSON in {SETTINGS_FILE}: {e}")
    except Exception as e:
        print(f"[ERROR] Failed to read {SETTINGS_FILE}: {e}")
        
    return {}

