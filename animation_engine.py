import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from collections import deque


class AnimationEngine:
    
    def __init__(self, window_width: int, window_height: int):
        self.window_width = window_width
        self.window_height = window_height
        
        self.MODES = {
            '1': 'lines',
            '2': 'convex_hull',
            '3': 'triangles',
            '4': 'trails'
        }
        self.current_mode = 'lines'
        
        self.COLOR_PRIMARY = (150, 255, 0)
        self.COLOR_SECONDARY = (200, 100, 255)
        self.COLOR_LANDMARK = (255, 255, 100)
        self.COLOR_CONNECTION = (255, 200, 0)
        self.COLOR_TRAIL = (255, 150, 100)
        self.COLOR_TEXT = (255, 255, 255)
        
        self.trail_history = deque(maxlen=20)
        self.max_trail_length = 20
        
    def set_mode(self, mode_key: str) -> bool:
        if mode_key in self.MODES:
            self.current_mode = self.MODES[mode_key]
            return True
        return False
    
    def get_mode_name(self) -> str:
        return self.current_mode.replace('_', ' ').title()
    
    def draw_landmarks(self, frame: np.ndarray, landmarks: List[Tuple[int, int]],
                      color: Tuple[int, int, int] = None, size: int = 6):
        if color is None:
            color = self.COLOR_LANDMARK
            
        for x, y in landmarks:
            cv2.circle(frame, (x, y), size, color, -1)
    
    def draw_lines(self, frame: np.ndarray, landmarks: List[Tuple[int, int]],
                   hand_index: int = 0):
        finger_tips = [4, 8, 12, 16, 20]
        
        for i in range(len(finger_tips) - 1):
            start = landmarks[finger_tips[i]]
            end = landmarks[finger_tips[i + 1]]
            
            color = self.COLOR_PRIMARY if hand_index == 0 else self.COLOR_SECONDARY
            cv2.line(frame, start, end, color, 3)
        
        self.draw_landmarks(frame, landmarks)
    
    def draw_convex_hull(self, frame: np.ndarray, landmarks: List[Tuple[int, int]],
                         hand_index: int = 0):
        points = np.array(landmarks, dtype=np.int32)
        
        try:
            hull = cv2.convexHull(points)
            color = self.COLOR_PRIMARY if hand_index == 0 else self.COLOR_SECONDARY
            
            if len(hull) > 2:
                cv2.polylines(frame, [hull], True, color, 3)
        except:
            self.draw_lines(frame, landmarks, hand_index)
        
        self.draw_landmarks(frame, landmarks)
    
    def draw_triangles(self, frame: np.ndarray, landmarks: List[Tuple[int, int]],
                       hand_index: int = 0):
        finger_tips = [4, 8, 12, 16, 20]
        color = self.COLOR_PRIMARY if hand_index == 0 else self.COLOR_SECONDARY
        
        for i in range(len(finger_tips) - 2):
            p1 = landmarks[finger_tips[i]]
            p2 = landmarks[finger_tips[i + 1]]
            p3 = landmarks[finger_tips[i + 2]]
            
            triangle = np.array([p1, p2, p3], dtype=np.int32)
            cv2.polylines(frame, [triangle], True, color, 2)
        
        self.draw_landmarks(frame, landmarks)
    
    def draw_trails(self, frame: np.ndarray, landmarks: List[Tuple[int, int]],
                    hand_index: int = 0):
        self.trail_history.append(landmarks)
        
        for frame_idx, frame_landmarks in enumerate(self.trail_history):
            alpha = int(255 * (frame_idx / max(len(self.trail_history), 1)))
            
            finger_tips = [4, 8, 12, 16, 20]
            
            for i in range(len(finger_tips) - 1):
                start = frame_landmarks[finger_tips[i]]
                end = frame_landmarks[finger_tips[i + 1]]
                
                color = self.COLOR_PRIMARY if hand_index == 0 else self.COLOR_SECONDARY
                color = tuple(int(c * (alpha / 255)) for c in color)
                
                thickness = max(1, 3 - frame_idx // 5)
                cv2.line(frame, start, end, color, thickness)
        
        self.draw_landmarks(frame, landmarks)
    
    def render_frame(self, frame: np.ndarray, all_hands: List[List[Tuple[int, int]]]):
        for hand_index, landmarks in enumerate(all_hands):
            if self.current_mode == 'lines':
                self.draw_lines(frame, landmarks, hand_index)
            elif self.current_mode == 'convex_hull':
                self.draw_convex_hull(frame, landmarks, hand_index)
            elif self.current_mode == 'triangles':
                self.draw_triangles(frame, landmarks, hand_index)
            elif self.current_mode == 'trails':
                self.draw_trails(frame, landmarks, hand_index)
        
        return frame
    
    def draw_ui(self, frame: np.ndarray, fps: float, hand_count: int, camera_id: int = 0) -> np.ndarray:
        overlay = frame.copy()
        
        panel_x, panel_y = 15, 15
        panel_w, panel_h = 320, 310
        padding = 15
        
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (25, 25, 25), -1)
        
        alpha = 0.75
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (90, 90, 90), 2)
        
        title_font = cv2.FONT_HERSHEY_DUPLEX
        main_font = cv2.FONT_HERSHEY_SIMPLEX
        text_color = (245, 245, 245)
        accent_color = (150, 255, 0)
        
        cv2.putText(frame, "TRACKER INFO", (panel_x + padding, panel_y + 35), title_font, 0.7, accent_color, 2, cv2.LINE_AA)
        cv2.line(frame, (panel_x + padding, panel_y + 50), (panel_x + panel_w - padding, panel_y + 50), (100, 100, 100), 1)
        
        y_offset = panel_y + 85
        spacing = 35
        
        def draw_stat(key, value, row):
            y_pos = y_offset + row * spacing
            cv2.putText(frame, key, (panel_x + padding, y_pos), main_font, 0.65, text_color, 1, cv2.LINE_AA)
            cv2.putText(frame, str(value), (panel_x + 110, y_pos), main_font, 0.65, accent_color, 2, cv2.LINE_AA)
        
        draw_stat("FPS:", f"{fps:.1f}", 0)
        draw_stat("Hands:", f"{hand_count}", 1)
        draw_stat("Camera:", f"{camera_id}", 2)
        draw_stat("Mode:", f"{self.get_mode_name()}", 3)
        
        controls_sep_y = y_offset + 3 * spacing + 20
        cv2.line(frame, (panel_x + padding, controls_sep_y), (panel_x + panel_w - padding, controls_sep_y), (100, 100, 100), 1)
        
        cv2.putText(frame, "CONTROLS", (panel_x + padding, controls_sep_y + 25), title_font, 0.55, accent_color, 1, cv2.LINE_AA)
        
        instructions = [
            "1-4 : Modes",
            "C   : Camera",
            "S   : Screenshot",
            "Q   : Quit"
        ]
        
        instr_x = panel_x + padding
        instr_y = controls_sep_y + 55
        
        for i, instr in enumerate(instructions):
            col = i % 2
            row = i // 2
            x_pos = instr_x + col * 150
            y_pos = instr_y + row * 25
            cv2.putText(frame, instr, (x_pos, y_pos), main_font, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        
        return frame
