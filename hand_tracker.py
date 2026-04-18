import cv2
import numpy as np
from typing import List, Tuple, Optional
import mediapipe as mp


class HandTracker:
    
    def __init__(self, max_num_hands: int = 2, min_detection_confidence: float = 0.7,
                 min_tracking_confidence: float = 0.5):
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        
        self.use_legacy_api = True
        try:
            if hasattr(mp, 'solutions'):
                self.mp_hands = mp.solutions.hands
                self.hands = self.mp_hands.Hands(
                    static_image_mode=False,
                    max_num_hands=max_num_hands,
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence
                )
            else:
                self.use_legacy_api = False
                self.init_fallback_detector()
        except Exception as e:
            self.use_legacy_api = False
            self.init_fallback_detector()
        
        self.WRIST = 0
        self.THUMB_TIP = 4
        self.INDEX_TIP = 8
        self.MIDDLE_TIP = 12
        self.RING_TIP = 16
        self.PINKY_TIP = 20
        
        self.FINGER_TIPS = [self.THUMB_TIP, self.INDEX_TIP, self.MIDDLE_TIP, 
                           self.RING_TIP, self.PINKY_TIP]
        
        self.last_results = None
    
    def init_fallback_detector(self):
        self.use_ycrb = True
    
    def process_frame(self, frame: np.ndarray) -> Optional[List]:
        try:
            if self.use_legacy_api:
                return self._process_frame_legacy(frame)
            else:
                return self._process_frame_fallback(frame)
        except Exception as e:
            return []
    
    def _process_frame_legacy(self, frame: np.ndarray) -> List:
        try:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(frame_rgb)
            self.last_results = results
            
            all_hand_points = []
            
            if results.multi_hand_landmarks is not None:
                image_height, image_width, _ = frame.shape
                
                for hand_landmarks in results.multi_hand_landmarks:
                    hand_points = []
                    
                    for landmark in hand_landmarks.landmark:
                        x = min(int(landmark.x * image_width), image_width - 1)
                        y = min(int(landmark.y * image_height), image_height - 1)
                        hand_points.append((x, y))
                    
                    if len(hand_points) == 21:
                        all_hand_points.append(hand_points)
            
            return all_hand_points if all_hand_points else []
        except Exception as e:
            return []
    
    def _process_frame_fallback(self, frame: np.ndarray) -> List:
        try:
            ycrb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            
            lower_skin = np.array([80, 133, 77], dtype=np.uint8)
            upper_skin = np.array([255, 173, 127], dtype=np.uint8)
            
            skin_mask = cv2.inRange(ycrb_frame, lower_skin, upper_skin)
            
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
            skin_mask = cv2.dilate(skin_mask, kernel, iterations=2)
            
            contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return []
            
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:self.max_num_hands]
            
            all_hand_points = []
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 2000:
                    continue
                
                if not self._is_valid_hand_shape(contour, area):
                    continue
                
                hand_points = self._extract_hand_points_from_contour(contour, frame.shape)
                
                if len(hand_points) >= 21:
                    all_hand_points.append(hand_points)
            
            return all_hand_points if all_hand_points else []
            
        except Exception as e:
            return []
    
    def _is_valid_hand_shape(self, contour, area: float) -> bool:
        x, y, w, h = cv2.boundingRect(contour)
        
        aspect_ratio = float(w) / h if h > 0 else 0
        if aspect_ratio < 0.4 or aspect_ratio > 2.5:
            return False
        
        try:
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = float(area) / hull_area
                if solidity < 0.6 or solidity > 1.0:
                    return False
        except:
            return False
        
        return True
    
    def _extract_hand_points_from_contour(self, contour, frame_shape) -> List[Tuple[int, int]]:
        hull = cv2.convexHull(contour)
        hull_points = hull.reshape(-1, 2)
        
        points = []
        
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            points.append((cx, cy))
        else:
            points.append((0, 0))
        
        if len(hull_points) > 0:
            step = max(1, len(hull_points) // 20)
            for i in range(20):
                idx = (i * step) % len(hull_points)
                pt = hull_points[idx]
                points.append((int(pt[0]), int(pt[1])))
        else:
            for i in range(20):
                points.append((0, 0))
        
        return points[:21]
    
    def get_landmarks_as_points(self, hand_landmarks, frame_width: int = None, 
                                 frame_height: int = None) -> List[Tuple[int, int]]:
        return hand_landmarks
    
    def get_landmarks_with_confidence(self, hand_landmarks, frame_width: int = None,
                                      frame_height: int = None) -> List[Tuple[int, int, float]]:
        return [(x, y, 0.5) for x, y in hand_landmarks]
    
    def get_finger_positions(self, points: List[Tuple[int, int]]) -> dict:
        if len(points) >= 21:
            return {
                'thumb': points[self.THUMB_TIP],
                'index': points[self.INDEX_TIP],
                'middle': points[self.MIDDLE_TIP],
                'ring': points[self.RING_TIP],
                'pinky': points[self.PINKY_TIP],
                'wrist': points[self.WRIST]
            }
        else:
            return {
                'thumb': (0, 0),
                'index': (0, 0),
                'middle': (0, 0),
                'ring': (0, 0),
                'pinky': (0, 0),
                'wrist': (0, 0)
            }
    
    def is_finger_raised(self, points: List[Tuple[int, int]], finger_name: str) -> bool:
        finger_joints = {
            'thumb': {'tip': self.THUMB_TIP, 'base': 1},
            'index': {'tip': self.INDEX_TIP, 'base': 5},
            'middle': {'tip': self.MIDDLE_TIP, 'base': 9},
            'ring': {'tip': self.RING_TIP, 'base': 13},
            'pinky': {'tip': self.PINKY_TIP, 'base': 17}
        }
        
        if finger_name not in finger_joints or len(points) < 21:
            return False
        
        tip_idx = finger_joints[finger_name]['tip']
        base_idx = finger_joints[finger_name]['base']
        
        return points[tip_idx][1] < points[base_idx][1]
    
    def get_raised_fingers(self, points: List[Tuple[int, int]]) -> List[str]:
        raised = []
        for finger in ['thumb', 'index', 'middle', 'ring', 'pinky']:
            if self.is_finger_raised(points, finger):
                raised.append(finger)
        return raised
    
    def get_finger_distance(self, points: List[Tuple[int, int]], 
                            finger1: str, finger2: str) -> float:
        finger_tips = {
            'thumb': self.THUMB_TIP,
            'index': self.INDEX_TIP,
            'middle': self.MIDDLE_TIP,
            'ring': self.RING_TIP,
            'pinky': self.PINKY_TIP,
            'wrist': self.WRIST
        }
        
        if finger1 not in finger_tips or finger2 not in finger_tips or len(points) < 21:
            return 0.0
        
        p1 = points[finger_tips[finger1]]
        p2 = points[finger_tips[finger2]]
        
        return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
