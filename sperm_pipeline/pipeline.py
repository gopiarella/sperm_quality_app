"""
Main Sperm Analysis Pipeline
Integrates all components for end-to-end sperm quality analysis
"""

import cv2
import numpy as np
import os
import json
import time
from typing import Dict, List, Tuple, Optional, Callable
import logging

from .detection import SpermDetector
from .tracking import SpermTracker
from .segmentation import SpermSegmentation
from .morphology import MorphologyAnalyzer
from .motility import MotilityAnalyzer

logger = logging.getLogger(__name__)

class SpermAnalysisPipeline:
    """
    Main pipeline for comprehensive sperm quality analysis
    """
    
    def __init__(self, 
                 detection_model_path: str,
                 maskrcnn_model_path: str,
                 hnk_model_path: str,
                 device: str = "cpu",
                 frame_skip: int = 1,
                 morph_every_n: int = 5,
                 maskrcnn_downscale: float = 1.0):
        """
        Initialize the complete sperm analysis pipeline
        
        Args:
            detection_model_path: Path to YOLOv8 detection model
            maskrcnn_model_path: Path to Mask R-CNN segmentation model
            hnk_model_path: Path to Head-Neck-Tail segmentation model
            device: Device to run inference on
            frame_skip: Process every N frames (1 = all frames)
            morph_every_n: Compute morphology every N frames
            maskrcnn_downscale: Downscale factor for Mask R-CNN (0.5-1.0)
        """
        self.device = device
        self.frame_skip = frame_skip
        self.morph_every_n = morph_every_n
        self.maskrcnn_downscale = maskrcnn_downscale
        
        # Initialize components
        self.detector = SpermDetector(detection_model_path, device)
        self.tracker = SpermTracker()
        self.segmenter = SpermSegmentation(maskrcnn_model_path, hnk_model_path, device)
        self.morphology_analyzer = MorphologyAnalyzer()
        self.motility_analyzer = MotilityAnalyzer()
        
        # Results storage
        self.trajectories = {}
        self.morphology_results = {}
        self.motility_results = {}
        self.frame_count = 0
        
        logger.info("Sperm analysis pipeline initialized successfully")
    
    def process_video(self, video_path: str, output_dir: str, 
                     progress_callback: Optional[Callable] = None) -> Dict:
        """
        Process a complete video for sperm analysis
        
        Args:
            video_path: Path to input video file
            output_dir: Directory to save outputs
            progress_callback: Optional callback for progress updates
            
        Returns:
            Dictionary containing analysis results and output paths
        """
        # A pipeline instance can serve multiple videos; never carry state across jobs.
        self.tracker = SpermTracker()
        self.trajectories = {}
        self.morphology_results = {}
        self.motility_results = {}
        self.frame_count = 0
        self.processed_video_path = None
        self.inference_video_path = None

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Get video properties
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        logger.info(f"Processing video: {total_frames} frames at {fps} FPS")
        
        # Initialize video writers
        processed_writer, inference_writer = self._init_video_writers(
            output_dir, fps, width, height
        )
        
        try:
            # Process frames
            frame_idx = 0
            processed_frames = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Skip frames if requested
                if frame_idx % self.frame_skip != 0:
                    frame_idx += 1
                    continue
                
                # Process single frame
                self._process_frame(frame, frame_idx, fps, inference_writer)
                
                # Update progress
                processed_frames += 1
                if progress_callback and processed_frames % 10 == 0:
                    progress = min(80, 10 + (processed_frames / max(1, total_frames // self.frame_skip)) * 70)
                    progress_callback(f"Processed {processed_frames} frames...", progress)
                
                frame_idx += 1
            
            # Generate processed video with trajectories
            self._generate_processed_video(video_path, processed_writer, fps)
            
            # Analyze results
            if progress_callback:
                progress_callback("Analyzing results...", 85)
            
            # Compute final analysis
            analysis_results = self._compute_final_analysis(fps)
            
            # Save results
            output_paths = self._save_results(output_dir, analysis_results)
            
            if progress_callback:
                progress_callback("Analysis complete!", 100)
            
            return {
                'analysis_results': analysis_results,
                'output_paths': output_paths,
                'video_properties': {
                    'total_frames': total_frames,
                    'fps': fps,
                    'width': width,
                    'height': height
                }
            }
            
        finally:
            cap.release()
            if processed_writer:
                processed_writer.release()
            if inference_writer:
                inference_writer.release()
    
    def _process_frame(self, frame: np.ndarray, frame_idx: int, fps: float, 
                      inference_writer: Optional[cv2.VideoWriter]):
        """
        Process a single frame
        
        Args:
            frame: Input frame
            frame_idx: Frame index
            fps: Frames per second
            inference_writer: Video writer for inference visualization
        """
        # Detect sperm heads
        detections = self.detector.detect_and_track(frame)

        # Assign stable track IDs via tracker and update trajectories
        detections = self._assign_track_ids(detections, frame_idx)
        
        # Get full sperm segments
        segments = self.segmenter.segment_full_sperm(frame)
        
        # Create inference visualization
        if inference_writer:
            inference_frame = self._create_inference_visualization(
                frame, detections, segments
            )
            inference_writer.write(inference_frame)
        
        # Analyze morphology for tracked sperm (every N frames)
        # Run only if we have segments from Mask R-CNN
        if segments and (frame_idx % self.morph_every_n == 0):
            self._analyze_morphology_for_frame(frame, detections, segments)

    def _assign_track_ids(self, detections: List[Dict], frame_idx: int) -> List[Dict]:
        """
        Update tracker with current detections and assign stable IDs to detections.
        """
        try:
            self.tracker.update_trajectories(detections)
        except Exception:
            return detections
        # Build quick lookup of last points at this frame
        last_points = {}
        all_traj = self.tracker.get_all_trajectories()
        for tid, traj in all_traj.items():
            if traj and traj[-1][0] == frame_idx:
                last_points[tid] = (traj[-1][1], traj[-1][2])
        # Assign nearest track for each detection
        for det in detections:
            cx, cy = det.get('center', (None, None))
            if cx is None or cy is None:
                continue
            best_id, best_dist = None, float('inf')
            for tid, (tx, ty) in last_points.items():
                d = (tx - cx) * (tx - cx) + (ty - cy) * (ty - cy)
                if d < best_dist:
                    best_dist = d
                    best_id = tid
            det['track_id'] = best_id
        return detections
    
    def _analyze_morphology_for_frame(self, frame: np.ndarray, 
                                    detections: List[Dict], 
                                    segments: List[Dict]):
        """
        Analyze morphology for detections in current frame
        
        Args:
            frame: Current frame
            detections: List of detections
            segments: List of full sperm segments
        """
        for detection in detections:
            track_id = detection.get('track_id')
            if track_id is None:
                continue
            
            # Find matching segment
            segment = self.segmenter.match_detection_to_segment(detection, segments)
            if segment is None:
                continue
            
            # Crop region for subpart analysis
            bbox = segment['bbox']
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            x1, y1 = max(0, x1-3), max(0, y1-3)
            x2, y2 = min(frame.shape[1], x2+3), min(frame.shape[0], y2+3)
            
            crop_img = frame[y1:y2, x1:x2]
            crop_mask = segment['mask'][y1:y2, x1:x2]
            
            # Segment subparts
            subparts = self.segmenter.segment_subparts(crop_img, crop_mask)
            
            # Analyze morphology
            morph_result = self.morphology_analyzer.analyze_morphology(
                subparts['head'], subparts['neck'], subparts['tail']
            )
            
            # Store result
            if track_id not in self.morphology_results:
                self.morphology_results[track_id] = []
            self.morphology_results[track_id].append(morph_result)
    
    def _create_inference_visualization(self, frame: np.ndarray, 
                                      detections: List[Dict], 
                                      segments: List[Dict]) -> np.ndarray:
        """
        Create inference visualization frame
        
        Args:
            frame: Original frame
            detections: List of detections
            segments: List of segments
            
        Returns:
            Visualization frame
        """
        vis_frame = frame.copy()
        
        # Draw segments with colormap
        for segment in segments:
            mask = (segment['mask'] * 255).astype(np.uint8)
            colored_mask = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
            mask_inv = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) > 0
            vis_frame[mask_inv] = cv2.addWeighted(vis_frame, 0.5, colored_mask, 0.5, 0)[mask_inv]
        
        # Draw segmentation bboxes (not head detection bboxes) and IDs
        for segment in segments:
            bbox = segment['bbox']
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Try to find matching detection for ID
            track_id = None
            for detection in detections:
                if self.segmenter.match_detection_to_segment(detection, [segment]) is not None:
                    track_id = detection.get('track_id')
                    break
            
            if track_id is not None:
                label = f"ID:{track_id}"
                cv2.putText(vis_frame, label, (x1, max(0, y1 - 10)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return vis_frame
    
    def _generate_processed_video(self, video_path: str, 
                                 writer: cv2.VideoWriter, fps: float):
        """
        Generate processed video with trajectory overlays
        
        Args:
            video_path: Path to original video
            writer: Video writer for processed video
            fps: Frames per second
        """
        if writer is None:
            logger.error("Processed video writer is None, cannot generate video")
            return
            
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Could not open video for processed output: {video_path}")
            return
        
        # Get all trajectories
        all_trajectories = self.tracker.get_all_trajectories()
        logger.info(f"Generating processed video with {len(all_trajectories)} trajectories")
        
        # Determine good quality sperm
        good_sperm_ids = self._identify_good_quality_sperm()
        logger.info(f"Good quality sperm IDs: {good_sperm_ids}")
        
        # Configuration for trajectory drawing
        MAX_TRAJECTORY_LENGTH = 30  # Show only last 30 points
        TRAJECTORY_THICKNESS = 1
        HEAD_MARKER_RADIUS = 3
        
        frame_idx = 0
        frames_written = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            processed_frame = frame.copy()
            
            # Draw trajectories
            trajectories_drawn = 0
            for track_id, trajectory in all_trajectories.items():
                # Filter trajectory points up to current frame
                current_trajectory = [(fi, x, y) for fi, x, y in trajectory if fi <= frame_idx]
                
                if len(current_trajectory) < 2:
                    continue
                
                # Show only latest path (last MAX_TRAJECTORY_LENGTH points)
                if len(current_trajectory) > MAX_TRAJECTORY_LENGTH:
                    current_trajectory = current_trajectory[-MAX_TRAJECTORY_LENGTH:]
                
                # Draw thin trajectory line
                color = (0, 255, 0) if track_id in good_sperm_ids else (0, 0, 255)
                points = [(int(x), int(y)) for _, x, y in current_trajectory]
                
                # Draw trajectory line
                for i in range(1, len(points)):
                    cv2.line(processed_frame, points[i-1], points[i], color, 
                            TRAJECTORY_THICKNESS, cv2.LINE_AA)
                
                # Draw head marker (latest position)
                if points:
                    head_pos = points[-1]
                    cv2.circle(processed_frame, head_pos, HEAD_MARKER_RADIUS, color, -1)
                    # Draw a small cross to mark head center
                    cv2.drawMarker(processed_frame, head_pos, color, 
                                 cv2.MARKER_CROSS, 4, 1)
                
                trajectories_drawn += 1
            
            # Write frame
            writer.write(processed_frame)
            frames_written += 1
            frame_idx += 1
            
            # Log progress every 100 frames
            if frames_written % 100 == 0:
                logger.info(f"Processed video: {frames_written} frames written, {trajectories_drawn} trajectories drawn")
        
        cap.release()
        logger.info(f"Processed video generation complete: {frames_written} frames written")
    
    def _identify_good_quality_sperm(self) -> set:
        """
        Identify sperm with good quality based on morphology and motility
        
        Returns:
            Set of track IDs for good quality sperm
        """
        good_sperm = set()
        
        # Analyze motility for all trajectories
        all_trajectories = self.tracker.get_all_trajectories()
        self.motility_results = self.motility_analyzer.analyze_batch(all_trajectories, 30.0)  # Assume 30 FPS
        
        for track_id in all_trajectories.keys():
            # Check morphology
            morph_ok = False
            if track_id in self.morphology_results and self.morphology_results[track_id]:
                # Use median morphology result
                morph_scores = [r['score'] for r in self.morphology_results[track_id]]
                morph_ok = np.median(morph_scores) > 0.5
            
            # Check motility
            mot_ok = False
            if track_id in self.motility_results:
                mot_label = self.motility_results[track_id]['label']
                mot_ok = mot_label == 'progressive'
            
            if morph_ok and mot_ok:
                good_sperm.add(track_id)
        
        return good_sperm
    
    def _compute_final_analysis(self, fps: float) -> List[Dict]:
        """
        Compute final analysis results
        
        Args:
            fps: Frames per second
            
        Returns:
            List of analysis results for each sperm
        """
        results = []
        all_trajectories = self.tracker.get_all_trajectories()
        
        for track_id in all_trajectories.keys():
            # Get morphology summary
            morph_summary = self._get_morphology_summary(track_id)
            
            # Get motility summary
            mot_summary = self.motility_results.get(track_id, {})
            
            # Determine overall status
            morph_ok = morph_summary.get('status') == 'normal'
            mot_ok = mot_summary.get('label') == 'progressive'
            
            status = 'good' if (morph_ok and mot_ok) else 'defective'
            
            feats = morph_summary.get('features', {})
            result = {
                'sperm_id': track_id,
                'status': status,
                'morphology_score': morph_summary.get('score', 0.0),
                'motility_score': 1.0 if mot_ok else (0.5 if mot_summary.get('label') == 'non_progressive' else 0.0),
                'morphology_features': feats,
                'motility_features': mot_summary,
                # Flattened fields expected by templates/index.html Detailed Report table
                'head_length': float(feats.get('head_length', 0.0)),
                'head_width': float(feats.get('head_width', 0.0)),
                'head_circularity': float(feats.get('head_circularity', 0.0)),
                'tail_length': float(feats.get('tail_length', 0.0)),
                'neck_angle_deg': float(feats.get('neck_angle_deg', 0.0)),
                'explainability': {
                    'morphology': morph_summary.get('reasons', []),
                    'motility': [mot_summary.get('label', 'unknown')]
                }
            }
            
            results.append(result)
        
        return results
    
    def _get_morphology_summary(self, track_id: int) -> Dict:
        """
        Get morphology summary for a track ID
        
        Args:
            track_id: Track ID
            
        Returns:
            Morphology summary dictionary
        """
        if track_id not in self.morphology_results or not self.morphology_results[track_id]:
            return {
                'status': 'defective',
                'score': 0.0,
                'reasons': ['no morphology data'],
                'features': {}
            }
        
        # Use median values across all frames
        morph_data = self.morphology_results[track_id]
        
        # Aggregate features
        features = {}
        for key in ['head_length', 'head_width', 'head_circularity', 'tail_length', 'neck_angle_deg']:
            values = [m['features'].get(key, 0) for m in morph_data if key in m['features']]
            features[key] = float(np.median(values)) if values else 0.0
        
        # Aggregate status and score
        scores = [m['score'] for m in morph_data]
        reasons = []
        for m in morph_data:
            reasons.extend(m['reasons'])
        
        # Remove duplicates
        reasons = list(set(reasons))
        
        status = 'normal' if np.median(scores) > 0.5 else 'defective'
        
        return {
            'status': status,
            'score': float(np.median(scores)),
            'reasons': reasons,
            'features': features
        }
    
    def _save_results(self, output_dir: str, analysis_results: List[Dict]) -> Dict:
        """
        Save analysis results to files
        
        Args:
            output_dir: Output directory
            analysis_results: Analysis results
            
        Returns:
            Dictionary of output file paths
        """
        # Create meta directory
        meta_dir = os.path.join(output_dir, 'meta')
        os.makedirs(meta_dir, exist_ok=True)
        
        # Save JSON results
        json_path = os.path.join(meta_dir, 'summary.json')
        with open(json_path, 'w') as f:
            json.dump(analysis_results, f, indent=2)
        
        # Save trajectories
        trajectories_path = os.path.join(meta_dir, 'trajectories.json')
        trajectories_data = {
            'fps': 30.0,  # Assume 30 FPS
            'trajectories': {str(k): [(int(fi), float(x), float(y)) for fi, x, y in v] 
                           for k, v in self.tracker.get_all_trajectories().items()}
        }
        with open(trajectories_path, 'w') as f:
            json.dump(trajectories_data, f, indent=2)
        
        # Save CSV results
        try:
            import pandas as pd
            
            # Summary CSV
            csv_data = []
            for result in analysis_results:
                csv_data.append({
                    'sperm_id': result['sperm_id'],
                    'status': result['status'],
                    'morphology_score': result['morphology_score'],
                    'motility_score': result['motility_score'],
                    'morphology_issues': ';'.join(result['explainability']['morphology']),
                    'motility_issues': ';'.join(result['explainability']['motility'])
                })
            
            csv_path = os.path.join(meta_dir, 'summary.csv')
            pd.DataFrame(csv_data).to_csv(csv_path, index=False)
            
        except ImportError:
            logger.warning("pandas not available, skipping CSV export")
            csv_path = None
        
        # Use actual written video paths if available
        processed_path = getattr(self, 'processed_video_path', os.path.join(output_dir, 'output_processed_video.mp4'))
        inference_path = getattr(self, 'inference_video_path', os.path.join(output_dir, 'output_inference_video.mp4'))
        return {
            'json_path': json_path,
            'csv_path': csv_path,
            'trajectories_path': trajectories_path,
            'processed_video': processed_path,
            'inference_video': inference_path
        }
    
    def _init_video_writers(self, output_dir: str, fps: float, 
                           width: int, height: int) -> Tuple[Optional[cv2.VideoWriter], Optional[cv2.VideoWriter]]:
        """
        Initialize video writers for processed and inference videos
        
        Args:
            output_dir: Output directory
            fps: Frames per second
            width: Video width
            height: Video height
            
        Returns:
            Tuple of (processed_writer, inference_writer)
        """
        # Ensure fps is valid
        if not fps or fps <= 0:
            fps = 30.0
            logger.warning(f"Invalid FPS, using default: {fps}")
        
        # Prefer MJPG AVI first for broad browser compatibility
        codecs = [
            ('MJPG', 'output_processed_video.avi'),
            ('mp4v', 'output_processed_video.mp4'),
            ('XVID', 'output_processed_video.avi'),
            ('DIVX', 'output_processed_video.avi')
        ]
        
        processed_writer = None
        for codec, filename in codecs:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            filepath = os.path.join(output_dir, filename)
            writer = cv2.VideoWriter(filepath, fourcc, fps, (width, height))
            if writer.isOpened():
                processed_writer = writer
                logger.info(f"Processed video writer initialized: {filepath} (codec: {codec})")
                # Remember actual path
                self.processed_video_path = filepath
                break
            else:
                writer.release()
        
        if processed_writer is None:
            logger.error("Failed to initialize processed video writer")
        
        # Prefer MJPG AVI first
        inference_codecs = [
            ('MJPG', 'output_inference_video.avi'),
            ('mp4v', 'output_inference_video.mp4'),
            ('XVID', 'output_inference_video.avi'),
            ('DIVX', 'output_inference_video.avi')
        ]
        
        inference_writer = None
        for codec, filename in inference_codecs:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            filepath = os.path.join(output_dir, filename)
            writer = cv2.VideoWriter(filepath, fourcc, fps, (width, height))
            if writer.isOpened():
                inference_writer = writer
                logger.info(f"Inference video writer initialized: {filepath} (codec: {codec})")
                self.inference_video_path = filepath
                break
            else:
                writer.release()
        
        if inference_writer is None:
            logger.error("Failed to initialize inference video writer")
        
        return processed_writer, inference_writer
