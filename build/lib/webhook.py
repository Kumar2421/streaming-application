import requests
import os

def send_webhook(track_id, conf, duration, img_paths):
   
    url = "https://webhook.site/d9be5b73-bccb-49a0-b043-fd25eedc23c1"
    data = {
        "track_id": str(track_id),
        "confidence": str(conf),
        "duration": str(duration),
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
