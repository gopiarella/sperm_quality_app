"""
Motility Analysis Module
Handles sperm motility classification based on trajectory analysis
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class MotilityAnalyzer:
    """
    Analyzes sperm motility based on trajectory characteristics
    """
    
    def __init__(self,
                 window_seconds: float = 1.0,
                 min_frames_for_class: int = 3,
                 immobile_disp_threshold: float = 2.0,
                 speed_threshold: float = 5.0,
                 linearity_threshold: float = 0.7):
        """
        Initialize motility analyzer with clinical criteria
        
        Args:
            window_seconds: Time window for analysis in seconds
            min_frames_for_class: Minimum frames required for classification
            immobile_disp_threshold: Displacement threshold for immotile classification (pixels)
            speed_threshold: Speed threshold for motility classification (pixels/second)
            linearity_threshold: Linearity threshold for progressive motility
        """
        self.window_seconds = window_seconds
        self.min_frames_for_class = min_frames_for_class
        self.immobile_disp_threshold = immobile_disp_threshold
        self.speed_threshold = speed_threshold
        self.linearity_threshold = linearity_threshold
    
    def analyze_motility(self, trajectory: List[Tuple[int, float, float]], 
                        fps: float) -> Dict:
        """
        Analyze motility characteristics of a sperm trajectory
        
        Args:
            trajectory: List of (frame_idx, x, y) tuples
            fps: Frames per second of the video
            
        Returns:
            Dictionary containing motility analysis results
        """
        if len(trajectory) < self.min_frames_for_class:
            return {
                'VCL': 0.0,
                'VAP': 0.0,
                'VSL': 0.0,
                'LIN': 0.0,
                'path_deviation': 0.0,
                'label': 'immotile',
                'reason': 'too_few_frames'
            }
        
        # Limit trajectory to analysis window
        max_frames = int(self.window_seconds * fps)
        if max_frames < len(trajectory):
            trajectory = trajectory[-max_frames:]
        
        # Extract coordinates
        coords = np.array([(p[1], p[2]) for p in trajectory], dtype=float)
        
        if len(coords) < 2:
            return {
                'VCL': 0.0,
                'VAP': 0.0,
                'VSL': 0.0,
                'LIN': 0.0,
                'path_deviation': 0.0,
                'label': 'immotile',
                'reason': 'insufficient_data'
            }
        
        # Calculate basic metrics
        metrics = self._calculate_motility_metrics(coords, trajectory, fps)
        
        # Classify motility
        label = self._classify_motility(metrics)
        
        return {
            'VCL': metrics['VCL'],
            'VAP': metrics['VAP'],
            'VSL': metrics['VSL'],
            'LIN': metrics['LIN'],
            'path_deviation': metrics['path_deviation'],
            'label': label
        }
    
    def _calculate_motility_metrics(self, coords: np.ndarray, 
                                   trajectory: List[Tuple[int, float, float]], 
                                   fps: float) -> Dict:
        """
        Calculate detailed motility metrics
        
        Args:
            coords: Array of (x, y) coordinates
            trajectory: Original trajectory with frame indices
            fps: Frames per second
            
        Returns:
            Dictionary of motility metrics
        """
        # Calculate path length and net displacement
        diffs = np.diff(coords, axis=0)
        segment_lengths = np.linalg.norm(diffs, axis=1)
        path_length = float(np.sum(segment_lengths)) if len(segment_lengths) > 0 else 0.0
        net_displacement = float(np.linalg.norm(coords[-1] - coords[0])) if len(coords) > 1 else 0.0
        
        # Calculate time duration
        total_time = (trajectory[-1][0] - trajectory[0][0]) / fps if trajectory[-1][0] != trajectory[0][0] else 1.0 / fps
        
        # VCL: Curvilinear velocity (path length / time)
        VCL = path_length / total_time if total_time > 0 else 0.0
        
        # VSL: Straight-line velocity (net displacement / time)
        VSL = net_displacement / total_time if total_time > 0 else 0.0
        
        # VAP: Average path velocity (smoothed path / time)
        if len(coords) >= 3:
            window = max(2, int(0.2 * len(coords)))
            kernel = np.ones(window) / window
            
            # Smooth coordinates
            xs = np.convolve(coords[:, 0], kernel, mode='same')
            ys = np.convolve(coords[:, 1], kernel, mode='same')
            smooth_coords = np.stack([xs, ys], axis=1)
            
            # Calculate smoothed path length
            smooth_diffs = np.diff(smooth_coords, axis=0)
            smooth_path_length = float(np.sum(np.linalg.norm(smooth_diffs, axis=1)))
            VAP = smooth_path_length / total_time if total_time > 0 else 0.0
            
            # Calculate path deviation
            path_deviation = float(np.mean(np.linalg.norm(coords - smooth_coords, axis=1)))
        else:
            VAP = VSL
            path_deviation = 0.0
        
        # LIN: Linearity (VSL / VCL)
        LIN = VSL / VCL if VCL > 1e-6 else 0.0
        
        return {
            'VCL': VCL,
            'VAP': VAP,
            'VSL': VSL,
            'LIN': LIN,
            'path_deviation': path_deviation,
            'net_displacement': net_displacement,
            'path_length': path_length
        }
    
    def _classify_motility(self, metrics: Dict) -> str:
        """
        Classify motility based on calculated metrics
        
        Args:
            metrics: Dictionary of motility metrics
            
        Returns:
            Motility classification label
        """
        VCL = metrics['VCL']
        VSL = metrics['VSL']
        LIN = metrics['LIN']
        net_displacement = metrics['net_displacement']
        
        # Check if immotile
        if (net_displacement < self.immobile_disp_threshold and 
            VCL < self.speed_threshold):
            return 'immotile'
        
        # Check if progressive
        if VCL >= self.speed_threshold and LIN >= self.linearity_threshold:
            return 'progressive'
        
        # Otherwise non-progressive
        return 'non_progressive'
    
    def analyze_batch(self, trajectories: Dict[int, List[Tuple[int, float, float]]], 
                     fps: float) -> Dict[int, Dict]:
        """
        Analyze motility for multiple trajectories
        
        Args:
            trajectories: Dictionary of track_id -> trajectory
            fps: Frames per second
            
        Returns:
            Dictionary of track_id -> motility analysis
        """
        results = {}
        for track_id, trajectory in trajectories.items():
            results[track_id] = self.analyze_motility(trajectory, fps)
        return results
