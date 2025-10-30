#!/usr/bin/env python3
"""
Animal Guard - Main Application
A real-time animal detection and tracking system
"""

import cv2
import argparse
import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from detector import AnimalDetector
from tracker import AnimalTracker
from utils.draw import DrawUtils


def main():
    """Main application entry point"""
    parser = argparse.ArgumentParser(description='Animal Guard - Real-time Animal Detection')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source (0 for webcam, or path to video file)')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='Path to YOLO model file')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold for detections')
    parser.add_argument('--mode', type=str, default='all',
                       choices=['animals', 'persons', 'vehicles', 'animals_persons', 'all'],
                       help='Detection mode: animals, persons, vehicles, animals_persons, all')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode (show track IDs and console debug info)')
    parser.add_argument('--save', action='store_true',
                       help='Save output video')
    parser.add_argument('--output', type=str, default='output.mp4',
                       help='Output video filename')
    
    args = parser.parse_args()
    
    # Setup logging
    if args.debug:
        logging.basicConfig(
            level=logging.DEBUG,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('logs/main.log'),
                logging.StreamHandler()
            ]
        )
    else:
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('logs/main.log')
            ]
        )
    
    # Initialize components
    detector = AnimalDetector(model_path=args.model, conf_threshold=args.conf, target_mode=args.mode, debug_mode=args.debug)
    tracker = AnimalTracker()
    drawer = DrawUtils(debug_mode=args.debug)
    
    # Show current mode info
    mode_info = detector.get_current_mode_info()
    logging.info(f"Detection Mode: {mode_info['description']}")
    logging.info(f"Target Classes: {mode_info['class_count']} classes")
    
    # Process video
    process_video(args.source, detector, tracker, drawer, args.save, args.output)


def process_video(source, detector, tracker, drawer, save_output=False, output_path='output.mp4'):
    """Process video stream with animal detection and tracking"""
    
    # Open video source
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        logging.error(f"Could not open video source {source}")
        return
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Setup video writer if saving
    writer = None
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    logging.info("Animal Guard is running... Press 'q' to quit")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect animals
            detections = detector.detect(frame)
            
            # Track animals
            tracked_objects = tracker.update(detections, frame)
            
            # Draw results
            annotated_frame = drawer.draw_detections(frame, tracked_objects)
            
            # Resize frame for display (optional - uncomment if you want to resize the frame itself)
            # display_frame = cv2.resize(annotated_frame, (1280, 720))
            # cv2.imshow('Animal Guard', display_frame)
            
            # Set window size and position (only once, but we'll do it each frame for simplicity)
            cv2.namedWindow('Animal Guard', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('Animal Guard', 1280, 720)  # Width: 1280, Height: 720
            cv2.moveWindow('Animal Guard', 100, 100)  # Position window at (100, 100)
            
            # Display frame
            cv2.imshow('Animal Guard', annotated_frame)
            
            # Save frame if requested
            if writer:
                writer.write(annotated_frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        logging.info("Stopping Animal Guard...")
    
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
