import cv2
import numpy as np
import sys
from pathlib import Path
from datetime import datetime

from hand_tracker import HandTracker
from animation_engine import AnimationEngine
from camera_utils import list_cameras, detect_available_cameras


class FingerTrackerApp:
    
    def __init__(self, camera_id: int = 0, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        self.running = True
        self.current_camera_id = camera_id
        self.available_cameras = detect_available_cameras()
        
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {camera_id}")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        self.hand_tracker = HandTracker(max_num_hands=2)
        self.animation_engine = AnimationEngine(width, height)
        
        self.fps = 0
        self.frame_count = 0
        self.last_time = cv2.getTickCount()
        
    def handle_key(self, key: int):
        if key == ord('q') or key == 27:
            self.running = False
        elif key == ord('s'):
            self.save_screenshot()
        elif key == ord('c') or key == ord('C'):
            self.show_camera_menu()
        elif chr(key) in ['1', '2', '3', '4']:
            if self.animation_engine.set_mode(chr(key)):
                print(f"Mode: {self.animation_engine.get_mode_name()}")
    
    def save_screenshot(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"screenshot_{timestamp}.png"
        cv2.imwrite(filename, self.current_frame)
        print(f"Screenshot saved: {filename}")
    
    def process_frame(self):
        ret, frame = self.cap.read()
        
        if not ret:
            return None, []
        
        frame = cv2.resize(frame, (self.width, self.height))
        hand_landmarks_list = self.hand_tracker.process_frame(frame)
        
        return frame, hand_landmarks_list if hand_landmarks_list else []
    
    def render(self, frame: np.ndarray, hand_landmarks: list) -> np.ndarray:
        frame = self.animation_engine.render_frame(frame, hand_landmarks)
        frame = self.animation_engine.draw_ui(frame, self.fps, len(hand_landmarks), self.current_camera_id)
        
        return frame
    
    def update_fps(self):
        current_time = cv2.getTickCount()
        fps_time = (current_time - self.last_time) / cv2.getTickFrequency()
        self.fps = 1.0 / fps_time if fps_time > 0 else 0
        self.last_time = current_time
    
    def show_camera_menu(self):
        print("\n" + "="*50)
        print("Available Cameras:")
        print("="*50)
        
        cameras_info = list_cameras()
        if not cameras_info:
            print("No cameras found!")
            return
        
        for idx, (camera_id, info) in enumerate(cameras_info, 1):
            marker = "→" if camera_id == self.current_camera_id else " "
            print(f"{marker} [{idx}] {info}")
        
        print("\nEnter camera number (or press Enter to cancel): ", end="")
        try:
            choice = input().strip()
            if choice and choice.isdigit():
                choice_idx = int(choice) - 1
                if 0 <= choice_idx < len(cameras_info):
                    new_camera_id = cameras_info[choice_idx][0]
                    self.change_camera(new_camera_id)
                else:
                    print("Invalid selection.")
        except KeyboardInterrupt:
            pass
        except Exception as e:
            print(f"Error: {e}")
        
        print("="*50 + "\n")
    
    def change_camera(self, new_camera_id: int):
        if new_camera_id == self.current_camera_id:
            print(f"Already using Camera {new_camera_id}")
            return
        
        print(f"Switching to Camera {new_camera_id}...")
        
        self.cap.release()
        
        self.cap = cv2.VideoCapture(new_camera_id)
        if not self.cap.isOpened():
            print(f"Failed to open Camera {new_camera_id}. Switching back...")
            self.cap = cv2.VideoCapture(self.current_camera_id)
            return
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        self.current_camera_id = new_camera_id
        print(f"Successfully switched to Camera {new_camera_id}")
    
    def run(self):
        print("Starting Finger Tracker")
        print("Controls: 1-4 (modes), S (screenshot), C (camera), Q (quit)\n")
        
        window_name = "Finger Tracker"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        try:
            while self.running:
                frame, hand_landmarks = self.process_frame()
                if frame is None:
                    break
                
                self.current_frame = frame.copy()
                frame = self.render(frame, hand_landmarks)
                self.update_fps()
                self.frame_count += 1
                
                cv2.imshow(window_name, frame)
                
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
                
                key = cv2.waitKey(1) & 0xFF
                if key != 255:
                    self.handle_key(key)
        
        except KeyboardInterrupt:
            print("Interrupted by user")
        except Exception as e:
            print(f"Error: {e}")
            raise
        finally:
            self.cleanup()
    
    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()


def main():
    try:
        available_cameras = detect_available_cameras()
        
        if not available_cameras:
            print("Error: No cameras found!")
            sys.exit(1)
        
        initial_camera_id = available_cameras[0]
        
        if len(available_cameras) > 1:
            print("="*50)
            print("Multiple cameras detected!")
            print("="*50)
            cameras_info = list_cameras()
            for idx, (camera_id, info) in enumerate(cameras_info, 1):
                marker = "→" if camera_id == initial_camera_id else " "
                print(f"{marker}[{idx}] {info}")
            
            print("\nSelect camera (enter number, or press Enter for default): ", end="")
            try:
                choice = input().strip()
                if choice and choice.isdigit():
                    choice_idx = int(choice) - 1
                    if 0 <= choice_idx < len(cameras_info):
                        initial_camera_id = cameras_info[choice_idx][0]
                    else:
                        print(f"Invalid choice. Using Camera {initial_camera_id}")
            except:
                pass
            print("="*50 + "\n")
        else:
            print(f"Using Camera {initial_camera_id}\n")
        
        app = FingerTrackerApp(camera_id=initial_camera_id, width=1280, height=720)
        app.run()
    except Exception as e:
        print(f"Failed to start application: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
