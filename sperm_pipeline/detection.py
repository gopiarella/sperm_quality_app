"""
Sperm Detection Module
Handles YOLOv8-based sperm head detection with ByteTrack integration
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from typing import List, Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)

class SpermDetector:
    """
    YOLOv8-based sperm head detector with ByteTrack integration
    """
    
    def __init__(self, model_path: str, device: str = "cpu", conf_threshold: float = 0.25):
        """
        Initialize the sperm detector
        
        Args:
            model_path: Path to YOLOv8 model weights
            device: Device to run inference on ('cpu' or 'cuda')
            conf_threshold: Confidence threshold for detections
        """
        self.model_path = model_path
        self.device = device
        self.conf_threshold = conf_threshold
        self.model = None
        self.tracker_name = "bytetrack.yaml"
        
        self._load_model()
    
    def _load_model(self):
        """Load the YOLOv8 model"""
        try:
            self.model = YOLO(self.model_path)
            logger.info(f"Successfully loaded YOLOv8 model from {self.model_path}")
        except Exception as e:
            logger.error(f"Failed to load YOLOv8 model: {e}")
            raise
    
    def detect_and_track(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect sperm heads in a single frame.
        Tracking IDs are not provided here; they will be assigned by the external SpermTracker.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of detection dictionaries without tracking IDs
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        try:
            # Use per-frame detection. Using .track() per frame resets tracker state; instead
            # assign stable IDs via our SpermTracker at the pipeline level.
            results = self.model.predict(
                frame,
                device=self.device,
                conf=self.conf_threshold,
                verbose=False
            )
            detections = []
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confidences = results[0].boxes.conf.cpu().numpy()
                for i, box in enumerate(boxes):
                    detection = {
                        'bbox': box.tolist(),  # [x1, y1, x2, y2]
                        'confidence': float(confidences[i]),
                        'track_id': None,
                        'center': self._get_center(box)
                    }
                    detections.append(detection)
            return detections
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return []
    
    def _get_center(self, bbox: np.ndarray) -> Tuple[float, float]:
        """Calculate center point of bounding box"""
        x1, y1, x2, y2 = bbox
        return (float((x1 + x2) / 2), float((y1 + y2) / 2))
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        """
        Detect sperm in a batch of frames
        
        Args:
            frames: List of input frames
            
        Returns:
            List of detection lists for each frame
        """
        all_detections = []
        for frame in frames:
            detections = self.detect_and_track(frame)
            all_detections.append(detections)
        return all_detections
