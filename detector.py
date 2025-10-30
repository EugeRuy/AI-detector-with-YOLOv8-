"""
Animal Detector Module
Handles animal detection using YOLO models
"""

import cv2
import numpy as np
import logging
from ultralytics import YOLO
from typing import List, Tuple, Dict, Any


class AnimalDetector:
    """Animal detection using YOLO models"""
    
    # COCO dataset animal classes (indices 0-79)
    ANIMAL_CLASSES = {
        0: 'person',  # Not strictly animal but often included
        1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus',
        6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant',
        11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat',
        16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant',
        21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella',
        26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis',
        31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove',
        36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle', 40: 'wine glass',
        41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl',
        46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli',
        51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake',
        56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table',
        61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote',
        66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven', 70: 'toaster',
        71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock', 75: 'vase',
        76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'
    }
    
    # Define different target groups
    TARGET_ANIMALS = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}  # bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe
    TARGET_PERSONS = {0}  # person
    TARGET_VEHICLES = {1, 2, 3, 4, 5, 6, 7, 8}  # bicycle, car, motorcycle, airplane, bus, train, truck, boat
    
    # Combined targets (union of all groups)
    TARGET_ALL = TARGET_ANIMALS | TARGET_PERSONS | TARGET_VEHICLES
    
    def __init__(self, model_path: str = 'yolov8n.pt', conf_threshold: float = 0.5, target_mode: str = 'all', debug_mode: bool = False):
        """
        Initialize the animal detector
        
        Args:
            model_path: Path to YOLO model file
            conf_threshold: Confidence threshold for detections
            target_mode: Detection mode ('animals', 'persons', 'vehicles', 'all', 'animals_persons')
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.target_mode = target_mode
        self.target_classes = self._get_target_classes(target_mode)
        self.debug_mode = debug_mode
        
        # Setup logging
        if debug_mode:
            logging.basicConfig(
                level=logging.DEBUG,
                format='%(asctime)s - %(levelname)s - %(message)s',
                handlers=[
                    logging.FileHandler('logs/detector.log'),
                    logging.StreamHandler()
                ]
            )
        else:
            logging.basicConfig(
                level=logging.INFO,
                format='%(asctime)s - %(levelname)s - %(message)s',
                handlers=[
                    logging.FileHandler('logs/detector.log')
                ]
            )
        
        logging.info(f"Animal Detector initialized with model: {model_path}, mode: {target_mode}")
    
    def _get_target_classes(self, mode: str) -> set:
        """Get target classes based on mode"""
        if mode == 'animals':
            return self.TARGET_ANIMALS
        elif mode == 'persons':
            return self.TARGET_PERSONS
        elif mode == 'vehicles':
            return self.TARGET_VEHICLES
        elif mode == 'animals_persons':
            return self.TARGET_ANIMALS | self.TARGET_PERSONS
        elif mode == 'all':
            return self.TARGET_ALL
        else:
            logging.warning(f"Unknown mode: {mode}, using 'all' mode")
            return self.TARGET_ALL
    
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect animals in the given frame
        
        Args:
            frame: Input image/frame as numpy array
            
        Returns:
            List of detection dictionaries with bbox, confidence, class_id, class_name
        """
        # Run YOLO detection
        results = self.model(frame, verbose=False)
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get detection info
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # Only process if confidence is above threshold
                    if confidence >= self.conf_threshold:
                        # Check if it's in our target classes
                        if class_id in self.target_classes:
                            class_name = self.ANIMAL_CLASSES.get(class_id, f'class_{class_id}')
                            
                            detection = {
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': confidence,
                                'class_id': class_id,
                                'class_name': class_name,
                                'center': (int((x1 + x2) / 2), int((y1 + y2) / 2))
                            }
                            detections.append(detection)
                            
                            # Debug output
                            if self.debug_mode:
                                logging.debug(f"Detected {detection['class_name']} (ID: {class_id}) with confidence {confidence:.2f}")
        
        # Apply Non-Maximum Suppression to remove duplicate detections
        if detections:
            detections = self._apply_nms(detections)
        
        return detections
    
    def _apply_nms(self, detections: List[Dict[str, Any]], iou_threshold: float = 0.5) -> List[Dict[str, Any]]:
        """
        Apply Non-Maximum Suppression to remove duplicate detections
        
        Args:
            detections: List of detection dictionaries
            iou_threshold: IoU threshold for suppression
            
        Returns:
            Filtered list of detections
        """
        if not detections:
            return []
        
        # Group detections by class
        class_groups = {}
        for det in detections:
            class_id = det['class_id']
            if class_id not in class_groups:
                class_groups[class_id] = []
            class_groups[class_id].append(det)
        
        # Apply NMS to each class separately
        filtered_detections = []
        for class_id, class_detections in class_groups.items():
            if len(class_detections) == 1:
                filtered_detections.extend(class_detections)
            else:
                # Sort by confidence (highest first)
                class_detections.sort(key=lambda x: x['confidence'], reverse=True)
                
                # Apply NMS
                kept_indices = self._nms_boxes(class_detections, iou_threshold)
                for idx in kept_indices:
                    filtered_detections.append(class_detections[idx])
        
        return filtered_detections
    
    def _nms_boxes(self, detections: List[Dict[str, Any]], iou_threshold: float) -> List[int]:
        """
        Apply NMS to a list of detections of the same class
        
        Args:
            detections: List of detections of the same class
            iou_threshold: IoU threshold for suppression
            
        Returns:
            List of indices to keep
        """
        if not detections:
            return []
        
        boxes = np.array([det['bbox'] for det in detections])
        scores = np.array([det['confidence'] for det in detections])
        
        # Convert to [x1, y1, x2, y2] format
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        # Calculate areas
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        
        # Sort by confidence
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            if order.size == 1:
                break
            
            # Calculate IoU with remaining boxes
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            
            # Keep boxes with IoU below threshold
            inds = np.where(ovr <= iou_threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def filter_animal_detections(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Filter detections to only include animals
        
        Args:
            detections: List of all detections
            
        Returns:
            Filtered list containing only animal detections
        """
        return [det for det in detections if det['class_id'] in self.TARGET_ANIMALS]
    
    def get_detection_summary(self, detections: List[Dict[str, Any]]) -> Dict[str, int]:
        """
        Get a summary of detected objects by class
        
        Args:
            detections: List of detections
            
        Returns:
            Dictionary with class names as keys and counts as values
        """
        summary = {}
        for det in detections:
            class_name = det['class_name']
            summary[class_name] = summary.get(class_name, 0) + 1
        return summary
    
    def set_target_mode(self, mode: str):
        """Change the target detection mode"""
        self.target_mode = mode
        self.target_classes = self._get_target_classes(mode)
        logging.info(f"Detection mode changed to: {mode}")
    
    def get_available_modes(self) -> Dict[str, set]:
        """Get all available detection modes and their target classes"""
        return {
            'animals': self.TARGET_ANIMALS,
            'persons': self.TARGET_PERSONS,
            'vehicles': self.TARGET_VEHICLES,
            'animals_persons': self.TARGET_ANIMALS | self.TARGET_PERSONS,
            'all': self.TARGET_ALL
        }
    
    def get_current_mode_info(self) -> Dict[str, Any]:
        """Get information about current detection mode"""
        mode_names = {
            'animals': 'Animals only',
            'persons': 'Persons only', 
            'vehicles': 'Vehicles only',
            'animals_persons': 'Animals and Persons',
            'all': 'All targets (Animals, Persons, Vehicles)'
        }
        
        return {
            'mode': self.target_mode,
            'description': mode_names.get(self.target_mode, 'Unknown mode'),
            'target_classes': self.target_classes,
            'class_count': len(self.target_classes)
        }
