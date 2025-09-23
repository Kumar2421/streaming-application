import requests
import os

def send_webhook(track_id, conf, duration, img_paths, roi_name, x1, y1, x2, y2):
  
    url = "https://webhook.site/46f420e2-df21-436b-991d-c773f55ff841"
    data = {
        "track_id": str(track_id),
        "confidence": str(conf),
        "duration": str(duration),
        "roi_name": str(roi_name),
        "bbox": {
            "x1": int(x1),
            "y1": int(y1),
            "x2": int(x2),
            "y2": int(y2),
            "width": int(x2 - x1),
            "height": int(y2 - y1)
        }
    }
    files = {}
    file_objects = []

    try:
        for i, path in enumerate(img_paths):
            f = open(path, 'rb')
            file_objects.append(f)
            files[f'image_{i}'] = (f'image_{i}.jpg', f, 'image/jpeg')
        response = requests.post(url, data=data, files=files)
        print(f"[WEBHOOK] Response code: {response.status_code}")
    except Exception as e:
        # print(f"[WEBHOOK ERROR] {e}")
        pass
    finally:
        for f in file_objects:
            f.close()
