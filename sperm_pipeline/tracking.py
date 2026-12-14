"""
Sperm Tracking Module
Handles trajectory tracking and management for detected sperm
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
from collections import defaultdict
import time

logger = logging.getLogger(__name__)

class SpermTracker:
    """
    Manages sperm trajectories and tracking state
    """
    
    def __init__(self, max_trajectory_length: int = 1000, iou_threshold: float = 0.3):
        """
        Initialize the sperm tracker
        
        Args:
            max_trajectory_length: Maximum number of points to keep per trajectory
            iou_threshold: IoU threshold for trajectory matching
        """
        self.max_trajectory_length = max_trajectory_length
        self.iou_threshold = iou_threshold
        self.trajectories = defaultdict(list)  # track_id -> [(frame_idx, x, y), ...]
        self.active_tracks = set()
        self.next_id = 1
        self.frame_idx = 0
        
    def update_trajectories(self, detections: List[Dict]) -> Dict[int, List[Tuple]]:
        """
        Update trajectories with new detections
        
        Args:
            detections: List of detection dictionaries from detector
            
        Returns:
            Dictionary of updated trajectories
        """
        current_tracks = set()
        
        for detection in detections:
            track_id = detection.get('track_id')
            center = detection['center']
            
            if track_id is not None:
                # Use provided track ID
                self.trajectories[track_id].append((self.frame_idx, center[0], center[1]))
                current_tracks.add(track_id)
            else:
                # Assign new track ID using IoU matching
                best_id = self._find_best_match(detection['bbox'])
                if best_id is not None:
                    self.trajectories[best_id].append((self.frame_idx, center[0], center[1]))
                    current_tracks.add(best_id)
                else:
                    # Create new track
                    new_id = self.next_id
                    self.trajectories[new_id].append((self.frame_idx, center[0], center[1]))
                    current_tracks.add(new_id)
                    self.next_id += 1
            
            # Trim trajectory if too long
            if len(self.trajectories[track_id or best_id or new_id]) > self.max_trajectory_length:
                self.trajectories[track_id or best_id or new_id] = \
                    self.trajectories[track_id or best_id or new_id][-self.max_trajectory_length:]
        
        self.active_tracks = current_tracks
        self.frame_idx += 1
        
        return dict(self.trajectories)
    
    def _find_best_match(self, bbox: List[float]) -> Optional[int]:
        """
        Find best matching trajectory for a detection using IoU
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Best matching track ID or None
        """
        best_id = None
        best_iou = 0.0
        
        for track_id in self.active_tracks:
            if not self.trajectories[track_id]:
                continue
                
            # Get last known position
            last_frame, last_x, last_y = self.trajectories[track_id][-1]
            
            # Simple distance-based matching (can be enhanced with IoU)
            # For now, use a simple proximity check
            if abs(last_frame - self.frame_idx) <= 2:  # Within 2 frames
                # Calculate approximate IoU with last detection
                # This is a simplified version - in practice, you'd store bbox info
                iou = 0.5  # Placeholder - implement proper IoU calculation
                
                if iou > best_iou and iou > self.iou_threshold:
                    best_iou = iou
                    best_id = track_id
        
        return best_id
    
    def get_trajectory(self, track_id: int) -> List[Tuple[int, float, float]]:
        """
        Get trajectory for a specific track ID
        
        Args:
            track_id: Track ID
            
        Returns:
            List of (frame_idx, x, y) tuples
        """
        return self.trajectories.get(track_id, [])
    
    def get_all_trajectories(self) -> Dict[int, List[Tuple[int, float, float]]]:
        """
        Get all trajectories
        
        Returns:
            Dictionary of all trajectories
        """
        return dict(self.trajectories)
    
    def get_active_trajectories(self) -> Dict[int, List[Tuple[int, float, float]]]:
        """
        Get trajectories for currently active tracks
        
        Returns:
            Dictionary of active trajectories
        """
        return {tid: traj for tid, traj in self.trajectories.items() 
                if tid in self.active_tracks}
    
    def reset(self):
        """Reset tracker state"""
        self.trajectories.clear()
        self.active_tracks.clear()
        self.next_id = 1
        self.frame_idx = 0
