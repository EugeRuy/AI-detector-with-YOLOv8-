"""
Animal Tracker Module
Handles tracking of detected animals across video frames
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
import time


class AnimalTracker:
    """Animal tracking with stable IDs and improved logic"""
    
    def __init__(self, max_age: int = 30, n_init: int = 3, max_distance: float = 100.0):
        """
        Initialize the animal tracker
        
        Args:
            max_age: Maximum number of frames to keep a track without detection
            n_init: Number of consecutive detections needed to start tracking
            max_distance: Maximum distance to associate detections with existing tracks
        """
        self.next_track_id = 1
        self.tracks = {}  # track_id -> Track object
        self.track_history = {}  # Store track history for visualization
        self.max_history_length = 30  # Maximum number of points to store per track
        self.max_age = max_age
        self.n_init = n_init
        self.max_distance = max_distance
        self.frame_count = 0
        
        print("Animal Tracker initialized with improved tracking")
    
    def update(self, detections: List[Dict[str, Any]], frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Update tracker with new detections using improved association logic
        
        Args:
            detections: List of detection dictionaries
            frame: Current video frame
            
        Returns:
            List of tracked objects with additional tracking information
        """
        self.frame_count += 1
        
        # Update existing tracks (mark as not seen)
        for track in self.tracks.values():
            track.time_since_update += 1
        
        # Associate detections with existing tracks
        associations = {}
        if detections and self.tracks:
            associations = self._associate_detections_to_tracks(detections)
            
            # Update matched tracks
            for track_id, det_idx in associations.items():
                if track_id in self.tracks and det_idx < len(detections):
                    det = detections[det_idx]
                    self.tracks[track_id].update(det, self.frame_count)
        
        # Create new tracks for unassigned detections
        used_detections = set(associations.values())
        
        for i, det in enumerate(detections):
            if i not in used_detections:
                new_track = Track(self.next_track_id, det, self.frame_count)
                self.tracks[self.next_track_id] = new_track
                self.next_track_id += 1
        
        # Remove old tracks
        tracks_to_remove = []
        for track_id, track in self.tracks.items():
            if track.time_since_update > self.max_age:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
            if track_id in self.track_history:
                del self.track_history[track_id]
        
        # Convert tracks to output format
        tracked_objects = []
        for track in self.tracks.values():
            if track.hits >= self.n_init:  # Only return confirmed tracks
                tracked_object = track.to_dict()
                tracked_object['track_history'] = self.track_history.get(track.track_id, [])
                tracked_objects.append(tracked_object)
                
                # Update track history
                self._update_track_history(track.track_id, track.center)
        
        return tracked_objects
    
    def _associate_detections_to_tracks(self, detections: List[Dict[str, Any]]) -> Dict[int, int]:
        """Associate detections to existing tracks using distance-based matching"""
        if not self.tracks or not detections:
            return {}
        
        # Calculate distances between all tracks and detections
        distances = {}
        for track_id, track in self.tracks.items():
            for i, det in enumerate(detections):
                distance = self._calculate_distance(track.center, det['center'])
                distances[(track_id, i)] = distance
        
        # Simple greedy association (nearest neighbor)
        associations = {}
        used_detections = set()
        
        # Sort by distance (closest first)
        sorted_distances = sorted(distances.items(), key=lambda x: x[1])
        
        for (track_id, det_idx), distance in sorted_distances:
            if distance <= self.max_distance and track_id not in associations and det_idx not in used_detections:
                associations[track_id] = det_idx
                used_detections.add(det_idx)
        
        return associations
    
    def _calculate_distance(self, point1: Tuple[int, int], point2: Tuple[int, int]) -> float:
        """Calculate Euclidean distance between two points"""
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def _update_track_history(self, track_id: int, center: Tuple[int, int]):
        """Update the history of a specific track"""
        if track_id not in self.track_history:
            self.track_history[track_id] = []
        
        self.track_history[track_id].append(center)
        
        # Keep only the last N points
        if len(self.track_history[track_id]) > self.max_history_length:
            self.track_history[track_id] = self.track_history[track_id][-self.max_history_length:]
    
    def _get_class_name(self, class_id: int) -> str:
        """Get class name from class ID"""
        class_names = {
            14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep',
            19: 'cow', 20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe'
        }
        return class_names.get(class_id, f'class_{class_id}')
    
    def get_track_summary(self, tracked_objects: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get a summary of current tracks
        
        Args:
            tracked_objects: List of tracked objects
            
        Returns:
            Dictionary with tracking statistics
        """
        if not tracked_objects:
            return {
                'total_tracks': 0,
                'tracks_by_class': {},
                'average_age': 0,
                'average_hits': 0
            }
        
        tracks_by_class = {}
        total_age = 0
        total_hits = 0
        
        for obj in tracked_objects:
            class_name = obj['class_name']
            tracks_by_class[class_name] = tracks_by_class.get(class_name, 0) + 1
            total_age += obj['age']
            total_hits += obj['hits']
        
        return {
            'total_tracks': len(tracked_objects),
            'tracks_by_class': tracks_by_class,
            'average_age': total_age / len(tracked_objects),
            'average_hits': total_hits / len(tracked_objects)
        }
    
    def clear_history(self):
        """Clear all track history"""
        self.track_history.clear()
    
    def remove_old_tracks(self, max_age_threshold: int = 100):
        """Remove tracks that haven't been updated for a long time"""
        current_tracks = list(self.track_history.keys())
        for track_id in current_tracks:
            if track_id not in self.track_history:
                continue
            
            # If track hasn't been updated recently, remove it
            if len(self.track_history[track_id]) > 0:
                # This is a simplified check - in practice you'd want to check actual time
                if len(self.track_history[track_id]) > max_age_threshold:
                    del self.track_history[track_id]


class Track:
    """Individual track object with stable ID and state management"""
    
    def __init__(self, track_id: int, detection: Dict[str, Any], frame_count: int):
        """
        Initialize a new track
        
        Args:
            track_id: Unique track identifier
            detection: Initial detection dictionary
            frame_count: Current frame number
        """
        self.track_id = track_id
        self.bbox = detection['bbox']
        self.center = detection['center']
        self.class_id = detection['class_id']
        self.class_name = detection['class_name']
        self.confidence = detection['confidence']
        
        # Tracking state
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.start_frame = frame_count
        self.last_update_frame = frame_count
    
    def update(self, detection: Dict[str, Any], frame_count: int):
        """Update track with new detection"""
        self.bbox = detection['bbox']
        self.center = detection['center']
        self.confidence = detection['confidence']
        self.class_id = detection['class_id']
        self.class_name = detection['class_name']
        
        # Update tracking state
        self.hits += 1
        self.age = frame_count - self.start_frame + 1
        self.time_since_update = 0
        self.last_update_frame = frame_count
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert track to dictionary format"""
        return {
            'track_id': self.track_id,
            'bbox': self.bbox,
            'center': self.center,
            'class_id': self.class_id,
            'class_name': self.class_name,
            'confidence': self.confidence,
            'age': self.age,
            'hits': self.hits,
            'time_since_update': self.time_since_update
        }
