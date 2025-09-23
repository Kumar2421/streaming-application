import os
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import time
import subprocess
import signal

SETTINGS_FILE = "stream_settings.json"
PROCESS = None

class SettingsChangeHandler(FileSystemEventHandler):
    def on_modified(self, event):
        global PROCESS
        if event.src_path.endswith(SETTINGS_FILE):
            print("[INFO] Detected settings change, restarting app...")
            if PROCESS:
                PROCESS.send_signal(signal.SIGINT)
                PROCESS.wait()
            PROCESS = subprocess.Popen(["python", "main.py"])

def main():
    global PROCESS
    PROCESS = subprocess.Popen(["python", "main.py"])
    observer = Observer()
    observer.schedule(SettingsChangeHandler(), ".", recursive=False)
    observer.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
        if PROCESS:
            PROCESS.terminate()

    observer.join()

if __name__ == "__main__":
    main()
