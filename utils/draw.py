"""
Drawing Utilities Module
Handles visualization of animal detections and tracking results
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Tuple


class DrawUtils:
    """Utility class for drawing detections and tracking visualizations"""
    
    def __init__(self, debug_mode=False):
        """Initialize drawing utilities with color schemes"""
        self.debug_mode = debug_mode
        # Color mapping by class ID for consistency
        self.class_id_colors = {
            # Animals (class IDs 14-23)
            14: (0, 255, 127),      # bird - Spring Green
            15: (255, 20, 147),     # cat - Deep Pink
            16: (255, 69, 0),       # dog - Orange Red
            17: (255, 215, 0),      # horse - Gold
            18: (138, 43, 226),     # sheep - Blue Violet
            19: (255, 140, 0),      # cow - Dark Orange
            20: (75, 0, 130),       # elephant - Indigo
            21: (139, 69, 19),      # bear - Saddle Brown
            22: (25, 25, 112),      # zebra - Midnight Blue
            23: (255, 165, 0),      # giraffe - Orange
            
            # Persons (class ID 0)
            0: (0, 191, 255),       # person - Deep Sky Blue
            
            # Vehicles (class IDs 1-8)
            1: (50, 205, 50),       # bicycle - Lime Green
            2: (220, 20, 60),       # car - Crimson
            3: (255, 0, 255),       # motorcycle - Magenta
            4: (0, 255, 255),       # airplane - Cyan
            5: (255, 215, 0),       # bus - Gold
            6: (128, 0, 128),       # train - Purple
            7: (255, 69, 0),        # truck - Orange Red
            8: (0, 191, 255)        # boat - Deep Sky Blue
        }
        
        # Default color for unknown classes
        self.default_color = (255, 255, 255)  # White
        
        # Font settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 1.0  # Increased font size
        self.font_thickness = 2
        self.text_thickness = 2  # Increased text thickness
        
        # Line settings
        self.line_thickness = 2
        self.track_line_thickness = 2
        
    def draw_detections(self, frame: np.ndarray, tracked_objects: List[Dict[str, Any]]) -> np.ndarray:
        """
        Draw bounding boxes and labels for tracked objects with enhanced styling
        
        Args:
            frame: Input frame
            tracked_objects: List of tracked objects
            
        Returns:
            Annotated frame
        """
        annotated_frame = frame.copy()
        
        for obj in tracked_objects:
            # Get object info
            bbox = obj['bbox']
            track_id = obj['track_id']
            class_name = obj['class_name']
            class_id = obj['class_id']  # Add this line to extract class_id
            confidence = obj['confidence']
            age = obj.get('age', 1)
            
            # Use a single color for all objects (simplified)
            color = (0, 255, 0)  # Bright green for all objects
            
            # Draw bounding box with solid, consistent thickness
            thickness = 3  # Fixed, solid thickness
            cv2.rectangle(annotated_frame, 
                         (bbox[0], bbox[1]), (bbox[2], bbox[3]), 
                         color, thickness)
            
            # Draw corner indicators with consistent thickness
            corner_length = 15  # Slightly longer corners
            corner_thickness = 3  # Same thickness as main box
            # Top-left corner
            cv2.line(annotated_frame, (bbox[0], bbox[1]), (bbox[0] + corner_length, bbox[1]), color, corner_thickness)
            cv2.line(annotated_frame, (bbox[0], bbox[1]), (bbox[0], bbox[1] + corner_length), color, corner_thickness)
            # Top-right corner
            cv2.line(annotated_frame, (bbox[2], bbox[1]), (bbox[2] - corner_length, bbox[1]), color, corner_thickness)
            cv2.line(annotated_frame, (bbox[2], bbox[1]), (bbox[2], bbox[1] + corner_length), color, corner_thickness)
            # Bottom-left corner
            cv2.line(annotated_frame, (bbox[0], bbox[3]), (bbox[0] + corner_length, bbox[3]), color, corner_thickness)
            cv2.line(annotated_frame, (bbox[0], bbox[3]), (bbox[0], bbox[3] - corner_length), color, corner_thickness)
            # Bottom-right corner
            cv2.line(annotated_frame, (bbox[2], bbox[3]), (bbox[2] - corner_length, bbox[3]), color, corner_thickness)
            cv2.line(annotated_frame, (bbox[2], bbox[3]), (bbox[2], bbox[3] - corner_length), color, corner_thickness)
            
            # Draw track ID label only in debug mode
            if self.debug_mode:
                label = f"#{track_id}"
                
                # Get text size
                (label_width, label_height), baseline = cv2.getTextSize(
                    label, self.font, self.font_scale, self.text_thickness
                )
                
                # Draw simple label background with consistent positioning
                label_x = bbox[0]
                label_y = bbox[1] - 15  # Fixed distance above box
                
                # Ensure label doesn't go off screen
                if label_y - label_height - baseline < 0:
                    label_y = bbox[3] + label_height + baseline
                
                # Background rectangle with solid fill
                cv2.rectangle(annotated_frame,
                             (label_x, label_y - label_height - baseline),
                             (label_x + label_width + 15, label_y + baseline),
                             color, -1)
                
                # Draw label text with consistent positioning
                cv2.putText(annotated_frame, label,
                           (label_x + 8, label_y),
                           self.font, self.font_scale, (255, 255, 255),
                           self.text_thickness)
            
            # Draw track history with fade effect (commented out for cleaner view)
            # if 'track_history' in obj and obj['track_history']:
            #     self._draw_track_history(annotated_frame, obj['track_history'], color)
        
        return annotated_frame
    
    def _draw_track_history(self, frame: np.ndarray, track_history: List[Tuple[int, int]], color: Tuple[int, int, int]):
        """
        Draw the movement trail of a tracked object with fade effect
        
        Args:
            frame: Input frame
            track_history: List of (x, y) coordinates representing track history
            color: Color for the track line
        """
        if len(track_history) < 2:
            return
        
        # Draw lines connecting track history points with fade effect
        for i in range(1, len(track_history)):
            # Calculate fade factor (older points are more transparent)
            fade_factor = i / len(track_history)
            faded_color = tuple(int(c * fade_factor) for c in color)
            
            # Vary line thickness based on recency
            thickness = max(1, int(self.track_line_thickness * fade_factor))
            
            cv2.line(frame, track_history[i-1], track_history[i],
                    faded_color, thickness)
            
            # Draw small circles at track points for better visibility
            if i % 3 == 0:  # Draw circles every 3 points to avoid clutter
                cv2.circle(frame, track_history[i], 2, faded_color, -1)
    
    def draw_detection_summary(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        """
        Draw a summary of detections on the frame
        
        Args:
            frame: Input frame
            detections: List of detections
            
        Returns:
            Frame with detection summary
        """
        annotated_frame = frame.copy()
        
        # Count detections by class
        class_counts = {}
        for det in detections:
            class_name = det['class_name']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # Draw summary in top-left corner
        y_offset = 30
        for class_name, count in class_counts.items():
            # For summary, we don't have class_id, so we'll use a default color
            color = self.default_color
            text = f"{class_name}: {count}"
            
            # Draw text background
            (text_width, text_height), baseline = cv2.getTextSize(
                text, self.font, self.font_scale, self.text_thickness
            )
            
            cv2.rectangle(annotated_frame,
                         (10, y_offset - text_height - baseline),
                         (10 + text_width, y_offset + baseline),
                         (0, 0, 0), -1)
            
            # Draw text
            cv2.putText(annotated_frame, text,
                       (10, y_offset),
                       self.font, self.font_scale, color,
                       self.text_thickness)
            
            y_offset += 25
        
        return annotated_frame
    
    def draw_tracking_info(self, frame: np.ndarray, tracked_objects: List[Dict[str, Any]]) -> np.ndarray:
        """
        Draw tracking statistics on the frame
        
        Args:
            frame: Input frame
            tracked_objects: List of tracked objects
            
        Returns:
            Frame with tracking information
        """
        annotated_frame = frame.copy()
        
        # Calculate tracking statistics
        total_tracks = len(tracked_objects)
        if total_tracks == 0:
            return annotated_frame
        
        avg_age = sum(obj['age'] for obj in tracked_objects) / total_tracks
        avg_hits = sum(obj['hits'] for obj in tracked_objects) / total_tracks
        
        # Draw tracking info in top-right corner
        info_texts = [
            f"Tracks: {total_tracks}",
            f"Avg Age: {avg_age:.1f}",
            f"Avg Hits: {avg_hits:.1f}"
        ]
        
        y_offset = 30
        for text in info_texts:
            # Get text size
            (text_width, text_height), baseline = cv2.getTextSize(
                text, self.font, self.font_scale, self.text_thickness
            )
            
            # Position text in top-right
            x_pos = frame.shape[1] - text_width - 10
            
            # Draw text background
            cv2.rectangle(annotated_frame,
                         (x_pos - 5, y_offset - text_height - baseline),
                         (x_pos + text_width + 5, y_offset + baseline),
                         (0, 0, 0), -1)
            
            # Draw text
            cv2.putText(annotated_frame, text,
                       (x_pos, y_offset),
                       self.font, self.font_scale, (255, 255, 255),
                       self.text_thickness)
            
            y_offset += 25
        
        return annotated_frame
    
    def draw_fps(self, frame: np.ndarray, fps: float) -> np.ndarray:
        """
        Draw FPS counter on the frame
        
        Args:
            frame: Input frame
            fps: Current FPS value
            
        Returns:
            Frame with FPS display
        """
        annotated_frame = frame.copy()
        
        fps_text = f"FPS: {fps:.1f}"
        
        # Position in bottom-left corner
        y_pos = frame.shape[0] - 10
        
        # Draw text background
        (text_width, text_height), baseline = cv2.getTextSize(
            fps_text, self.font, self.font_scale, self.text_thickness
        )
        
        cv2.rectangle(annotated_frame,
                     (10, y_pos - text_height - baseline),
                     (10 + text_width, y_pos + baseline),
                     (0, 0, 0), -1)
        
        # Draw text
        cv2.putText(annotated_frame, fps_text,
                   (10, y_pos),
                   self.font, self.font_scale, (0, 255, 0),
                   self.text_thickness)
        
        return annotated_frame
    
    def draw_alert_box(self, frame: np.ndarray, message: str, alert_type: str = "info") -> np.ndarray:
        """
        Draw an alert box on the frame
        
        Args:
            frame: Input frame
            message: Alert message
            alert_type: Type of alert ("info", "warning", "error")
            
        Returns:
            Frame with alert box
        """
        annotated_frame = frame.copy()
        
        # Alert colors
        alert_colors = {
            "info": (0, 255, 0),      # Green
            "warning": (0, 255, 255),  # Yellow
            "error": (0, 0, 255)       # Red
        }
        
        color = alert_colors.get(alert_type, alert_colors["info"])
        
        # Position alert in center of frame
        frame_height, frame_width = frame.shape[:2]
        
        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(
            message, self.font, self.font_scale, self.text_thickness
        )
        
        # Calculate box dimensions
        box_width = text_width + 40
        box_height = text_height + 20
        
        # Calculate box position (center)
        box_x = (frame_width - box_width) // 2
        box_y = (frame_height - box_height) // 2
        
        # Draw alert box
        cv2.rectangle(annotated_frame,
                     (box_x, box_y),
                     (box_x + box_width, box_y + box_height),
                     color, 3)
        
        # Draw text
        text_x = box_x + 20
        text_y = box_y + box_height // 2 + text_height // 2
        
        cv2.putText(annotated_frame, message,
                   (text_x, text_y),
                   self.font, self.font_scale, color,
                   self.text_thickness)
        
        return annotated_frame
