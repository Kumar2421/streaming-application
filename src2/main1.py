from flask import Flask, render_template, Response, jsonify
from flask_socketio import SocketIO, emit
from number_plate_deduction import NumberPlateDetector
import cv2
import base64
import numpy as np
import threading
import time
import os

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

# Global variables
detector = None
frame_buffer = None
latest_results = []

# Initialize the detector
def init_detector():
    global detector
    model_path = "src/weights/model_training/number_plate_detection_project/train/weights/best.pt"
    detector = NumberPlateDetector(model_path)

# Background thread for processing frames
def process_frames():
    global frame_buffer, latest_results
    
    while True:
        if frame_buffer is not None:
            try:
                # Process the frame
                frame = frame_buffer.copy()
                results = detector.detect_plates(frame)
                
                # Convert frame to JPEG
                _, buffer = cv2.imencode('.jpg', frame)
                frame_data = base64.b64encode(buffer).decode('utf-8')
                
                # Send results to all clients
                socketio.emit('frame_update', {
                    'frame': frame_data,
                    'results': results
                })
                
                latest_results = results
                
            except Exception as e:
                print(f"Error processing frame: {e}")
        
        time.sleep(0.03)  # ~30 FPS

# API endpoint to get the latest results
@app.route('/api/results', methods=['GET'])
def get_results():
    return jsonify(latest_results)

# Web page route
@app.route('/')
def index():
    return render_template('index1.html')

# Video feed endpoint
@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            if frame_buffer is not None:
                _, buffer = cv2.imencode('.jpg', frame_buffer)
                frame = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.03)
    
    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# Socket.IO event for receiving frames from client
@socketio.on('frame')
def handle_frame(data):
    global frame_buffer
    try:
        # Convert base64 image to OpenCV format
        img_data = base64.b64decode(data.split(',')[1])
        nparr = np.frombuffer(img_data, np.uint8)
        frame_buffer = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"Error processing frame: {e}")

if __name__ == '__main__':
    # Initialize detector
    init_detector()
    
    # Start frame processing thread
    processing_thread = threading.Thread(target=process_frames, daemon=True)
    processing_thread.start()
    
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    
    # Run the app
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)