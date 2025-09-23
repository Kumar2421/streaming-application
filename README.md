# BoxMOT - Multi-Object Tracking and Analytics Platform

BoxMOT is a powerful real-time multi-object tracking and analytics platform built with Python, FastAPI, and YOLO. It provides comprehensive object detection, tracking, and analysis capabilities for video streams, with support for multiple camera inputs, ROI-based analytics, and safety detection features.

## 🔥 Features

- **Multi-Object Tracking**: Track multiple objects across video streams with support for various tracking algorithms
- **Real-time Analytics**: Get insights on object movements, counts, and patterns
- **Safety Detection**: Built-in models for fire, smoke, and safety equipment detection
- **Vehicle Analysis**: License plate detection and vehicle tracking
- **ROI-based Processing**: Define regions of interest for focused analysis
- **Web Interface**: Modern, responsive dashboard for monitoring and control
- **RESTful API**: Programmatic access to all functionality
- **Image Gallery**: Browse and manage captured images and detections
- **Motion Detection**: Configurable motion detection with statistics
- **Homography Support**: For accurate spatial measurements and analytics

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- Docker (optional, for containerized deployment)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/boxmot.git
   cd boxmot
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download YOLO models (or place your custom models in the appropriate directory)

### Configuration

1. Copy the example configuration file and modify as needed:
   ```bash
   cp config.example.py config.py
   ```

2. Update the configuration with your camera sources and settings

## 🖥️ Running the Application

### Development Mode

```bash
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

Access the web interface at: http://localhost:8000

### Production Deployment

For production, it's recommended to use a process manager like PM2:

```bash
# Install PM2 if not already installed
npm install -g pm2

# Start the application
pm2 start ecosystem.config.js
```

## 📊 Features in Detail

### Object Tracking
- Support for multiple tracking algorithms (ByteTrack, DeepSORT, etc.)
- Configurable tracking parameters
- Real-time visualization of tracked objects

### Analytics Dashboard
- Live stream monitoring
- Object counting and statistics
- Timeline view of detections
- Detection heatmaps

### Safety Features
- Fire and smoke detection
- Safety equipment detection (hard hats, vests, etc.)
- Configurable alerts and notifications

### Image Gallery
- Browse captured images
- Filter by stream, date, and detection type
- View image metadata
- Delete unwanted captures

## 📚 API Documentation

Once the application is running, access the interactive API documentation at:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [BoxMOT](https://github.com/mikel-brostrom/yolo_tracking)
- [FastAPI](https://fastapi.tiangolo.com/)
- [OpenCV](https://opencv.org/)

---
