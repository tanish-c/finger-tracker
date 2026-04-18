import cv2
from typing import List, Tuple


def detect_available_cameras(max_cameras: int = 10) -> List[int]:
    available_cameras = []
    
    for camera_id in range(max_cameras):
        cap = cv2.VideoCapture(camera_id)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available_cameras.append(camera_id)
            cap.release()
    
    return available_cameras


def get_camera_info(camera_id: int) -> Tuple[bool, str]:
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        return False, f"Camera {camera_id}: Not available"
    
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        info = f"Camera {camera_id}: {width}x{height} @ {fps}fps"
        cap.release()
        return True, info
    except:
        cap.release()
        return True, f"Camera {camera_id}: Available"


def list_cameras() -> List[Tuple[int, str]]:
    available_cameras = detect_available_cameras()
    
    cameras_info = []
    for camera_id in available_cameras:
        is_available, info = get_camera_info(camera_id)
        if is_available:
            cameras_info.append((camera_id, info))
    
    return cameras_info
