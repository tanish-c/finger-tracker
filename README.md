# Finger Tracker

Real-time hand tracking and visualization application with animated finger connections. Detects hand landmarks using MediaPipe and renders dynamic visualizations with multiple animation modes.

## Features

- **Real-time Hand Detection**: Uses MediaPipe for accurate 21-point hand landmark detection
- **Multiple Visualization Modes**: Choose from lines, convex hull, triangles, and motion trails
- **Multi-hand Support**: Detects and tracks up to 2 hands simultaneously
- **Camera Switching**: Dynamically switch between available cameras
- **Performance Metrics**: Real-time FPS display and hand count tracking
- **Screenshot Capture**: Save frames during execution
- **Fallback Mode**: OpenCV-based fallback detection if MediaPipe is unavailable

## Requirements

- Python 3.7+
- OpenCV 4.8.0+
- NumPy 1.26.0+
- MediaPipe 0.10.0+
- SciPy 1.10.0+ (optional, for advanced features)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd finger-tracker
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the application:
```bash
python main.py
```

The application will:
1. Detect available cameras on your system
2. If multiple cameras are found, let you choose which one to use
3. Open a window displaying real-time hand tracking with visualization

## Controls

| Key | Action |
|-----|--------|
| `1` | Switch to lines mode |
| `2` | Switch to convex hull mode |
| `3` | Switch to triangles mode |
| `4` | Switch to motion trails mode |
| `C` | Open camera selection menu |
| `S` | Save screenshot |
| `Q` or `ESC` | Exit application |

## Visualization Modes

- **Lines**: Simple connections between finger tips
- **Convex Hull**: Outline of the hand shape
- **Triangles**: Triangular connections between finger triplets
- **Trails**: Motion history with fading effect

## Project Structure

```
.
├── main.py                # Application entry point
├── hand_tracker.py        # Hand detection module
├── animation_engine.py    # Rendering and visualization
├── camera_utils.py        # Camera detection utilities
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Technical Details

### Hand Landmark Detection

The application uses MediaPipe's hand detection model which provides:
- 21 3D landmarks per hand (including finger tips, joints, and wrist)
- Confidence scores for each landmark
- Support for both left and right hands

### Animation Engine

The animation engine renders different visualization patterns:
- Real-time rendering with OpenCV
- Support for multiple hands with color differentiation
- Efficient trail history management with deque

### Camera Utilities

Automatic camera detection across supported devices with:
- Resolution and FPS detection
- Graceful fallback to default camera
- Dynamic camera switching without restart

## Performance

- Target 30 FPS at 1280x720 resolution
- Real-time display of FPS metrics
- Optimized for systems with integrated graphics

## Troubleshooting

**No cameras detected**
- Ensure your camera is properly connected
- Check if another application is using the camera
- Try different camera indices (0, 1, 2, etc.)

**Poor hand detection**
- Ensure adequate lighting
- Keep hands fully visible in the frame
- Adjust distance from camera (0.5-2 meters recommended)

**Performance issues**
- Reduce resolution in the code
- Close other applications
- Check CPU/GPU usage

## License

This project is provided as-is for educational and personal use.

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.
