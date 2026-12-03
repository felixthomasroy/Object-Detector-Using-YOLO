# Object Detector Using YOLO

### AI-Powered Real-Time Object Detection and Visual Analytics

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Object%20Detection-8B5CF6)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![SAHI](https://img.shields.io/badge/SAHI-Sliced%20Inference-059669)

## Overview

VisionTrack AI is an AI-powered computer vision platform designed for real-time object detection, image analysis, video processing, live webcam monitoring and interactive visual analytics.

The application integrates pretrained YOLOv8 deep learning models with Slicing Aided Hyper Inference (SAHI) and Test-Time Augmentation (TTA) to improve detection capabilities across different image resolutions, object sizes and complex visual environments.

Built with Streamlit, the platform provides a professional and interactive interface for configuring detection parameters, visualizing predictions and analyzing detection statistics.

## Key Features

### Image Object Detection

- Supports JPG, JPEG and PNG images.
- Supports portrait, landscape, panoramic and high-resolution images.
- Preserves original image dimensions.
- Detects multiple objects with bounding boxes.
- Displays object labels and confidence scores.
- Supports annotated image downloads.
- Supports small and distant object detection using SAHI.

### Video Object Detection

- Frame-by-frame video processing using OpenCV.
- Object detection across uploaded video footage.
- Annotated video generation and download.
- Processing FPS and detection statistics.
- Configurable inference parameters.

### Real-Time Webcam Detection

- Live object detection through webcam feeds.
- Real-time bounding box visualization.
- Object classification and confidence scores.
- Live FPS monitoring.
- CPU and supported CUDA GPU inference.

### Detection Analytics

- Total detection counts.
- Object category distribution.
- Average confidence scores.
- Interactive data visualization.
- Detection session history.
- Model performance statistics.

Video detection counts represent detections across frames,
not necessarily unique tracked objects.

### Advanced Detection Configuration

- Multiple pretrained YOLOv8 models.
- Adjustable confidence threshold.
- Configurable Intersection over Union (IoU).
- Non-Maximum Suppression (NMS).
- Adjustable inference resolution.
- Object category filtering.
- Test-Time Augmentation (TTA).
- SAHI-based sliced inference.
- Configurable slice dimensions and overlap.

### Professional User Interface

- Enterprise-inspired light theme.
- Dark forest-green accents.
- Horizontal navigation.
- Interactive configuration panels.
- Detection information cards.
- Dedicated analytics dashboard.
- Responsive layout.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLOv8 | Deep learning object detection |
| Ultralytics | Model loading and inference |
| PyTorch | Deep learning framework |
| OpenCV | Image and video processing |
| SAHI | Small-object and sliced inference |
| Streamlit | Interactive web application |
| Streamlit-WebRTC | Real-time webcam processing |
| NumPy | Numerical computation |
| Pandas | Data processing and analytics |
| Plotly | Interactive data visualization |
| Pillow | Image handling and preprocessing |
| HTML and CSS | Custom interface styling |

## Supported Models

| Model | Speed | Detection Capability |
|---|---|---|
| YOLOv8n | Fast | Lightweight inference |
| YOLOv8s | Balanced | General-purpose detection |
| YOLOv8m | Slower | Higher detection capability |

The models are pretrained on the COCO dataset, supporting 80 common object categories without requiring additional model training.

## Detection Strategies

### Standard Inference

Performs conventional YOLOv8 object detection.
Suitable for general-purpose detection and faster processing.

### Test-Time Augmentation (TTA)

Applies image transformations during inference to potentially improve detection performance in challenging images.

### Sliced Inference (SAHI)

Divides high-resolution images into overlapping regions, performs object detection on individual slices and merges predictions.

This approach is particularly useful for:

- Small-object detection
- Distant vehicles
- Crowded environments
- Aerial photography
- High-resolution images
- Complex visual scenes

## System Architecture

```text
Input Source
     |
     v
Image / Video / Webcam
     |
     v
Image Preprocessing
     |
     v
YOLOv8 Detection Engine
     |
     +-- Standard Inference
     +-- Test-Time Augmentation
     +-- SAHI Sliced Inference (Images)
     |
     v
Bounding Box Predictions
     |
     v
Detection Postprocessing
     |
     v
Annotated Visual Output
     |
     v
Interactive Analytics Dashboard
```

## Project Structure

```text
VisionTrack-AI/
|
|-- app.py
|
|-- models/
|   |-- yolov8n.pt
|   |-- yolov8s.pt
|   |-- yolov8m.pt
|
|-- modules/
|   |-- __init__.py
|   |-- detector.py
|   |-- image_processor.py
|   |-- video_processor.py
|   |-- webcam_processor.py
|   |-- analytics.py
|
|-- utils/
|   |-- __init__.py
|   |-- helpers.py
|
|-- outputs/
|   |-- images/
|   |-- videos/
|
|-- .streamlit/
|   |-- config.toml
|
|-- requirements.txt
|-- .gitignore
|-- README.md
```

Model weights and generated outputs are excluded from
version control.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/felixthomasroy/VisionTrack-AI.git
cd VisionTrack-AI
```

### 2. Create a virtual environment

```bash
py -3.11 -m venv venv
```

### 3. Activate the virtual environment

Windows Command Prompt:

```bash
venv\Scripts\activate.bat
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Download pretrained models

```bash
mkdir models
cd models
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt'); YOLO('yolov8s.pt'); YOLO('yolov8m.pt')"
cd ..
```

### 6. Launch the application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## Recommended Detection Settings

| Use Case | Model | Resolution | Strategy |
|---|---|---|---|
| General images | YOLOv8m | 960 | TTA |
| Small objects | YOLOv8m | 640 | SAHI |
| High-resolution images | YOLOv8m | 960 | SAHI |
| Video processing | YOLOv8s | 640 | Standard |
| Live webcam | YOLOv8n | 480 | Standard |
| Fast CPU inference | YOLOv8n | 640 | Standard |

## Potential Applications

- Intelligent surveillance
- Traffic monitoring
- Smart city solutions
- Retail analytics
- Vehicle detection
- Crowd monitoring
- Industrial automation
- Visual inspection
- Computer vision research
- AI-powered monitoring systems

## Limitations

- Pretrained models support the 80 COCO object categories.
- Detection accuracy depends on image quality, lighting,
  occlusion and object size.
- Higher inference resolutions require more computational
  resources.
- SAHI and TTA may increase processing time.
- Real-time performance depends on available hardware.
- Detection confidence is not equivalent to measured accuracy.
- Large images are subject to available memory and upload limits.

## Future Enhancements

- Multi-object tracking using ByteTrack and BoT-SORT.
- Unique object counting.
- Custom dataset training.
- PPE and helmet detection.
- Vehicle counting and line-crossing detection.
- Region-of-interest monitoring.
- Object detection heatmaps.
- Automated detection reports.
- REST API integration using FastAPI.
- Cloud deployment and Docker containerization.
- Database integration.

## Learning Outcomes

This project demonstrates practical implementation of:

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Computer Vision
- Convolutional Neural Networks
- Object Detection
- Image Processing
- Video Processing
- Real-Time Inference
- Transfer Learning Concepts
- Model Optimization
- Data Analytics
- Interactive Dashboard Development
- Python Application Development

## Developer

**Felix Thomas Roy**

Computer Science Engineer | AI & ML Developer

GitHub: https://github.com/felixthomasroy

## Keywords

Artificial Intelligence, Machine Learning, Deep Learning,
Computer Vision, YOLOv8, Ultralytics, PyTorch, OpenCV,
SAHI, Sliced Inference, Small Object Detection,
Real-Time Object Detection, Image Processing,
Video Analytics, Webcam Detection, Bounding Boxes,
COCO Dataset, Test-Time Augmentation, NMS, IoU,
Python, Streamlit, Plotly, Data Visualization,
AI Dashboard, Visual Intelligence, Neural Networks.

---

Developed as a practical computer vision and
artificial intelligence project.
