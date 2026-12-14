"""
Sperm Segmentation Module
Handles full sperm segmentation using Mask R-CNN and subpart segmentation
"""

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from PIL import Image
from torchvision.transforms import functional as F
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class SpermSegmentation:
    """
    Handles full sperm segmentation and subpart analysis
    """
    
    def __init__(self, maskrcnn_path: str, hnk_path: str, device: str = "cpu", 
                 num_classes: int = 2, threshold: float = 0.5):
        """
        Initialize segmentation models
        
        Args:
            maskrcnn_path: Path to Mask R-CNN model weights
            hnk_path: Path to Head-Neck-Tail segmentation model
            device: Device to run inference on
            num_classes: Number of classes for Mask R-CNN
            threshold: Confidence threshold for segmentation
        """
        self.maskrcnn_path = maskrcnn_path
        self.hnk_path = hnk_path
        self.device = device
        self.num_classes = num_classes
        self.threshold = threshold
        
        self.maskrcnn_model = None
        self.hnk_model = None
        
        self._load_models()
    
    def _load_models(self):
        """Load segmentation models"""
        try:
            # Load Mask R-CNN
            self.maskrcnn_model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights=None)
            
            # Update predictor heads
            in_features = self.maskrcnn_model.roi_heads.box_predictor.cls_score.in_features
            self.maskrcnn_model.roi_heads.box_predictor = FastRCNNPredictor(
                in_features, self.num_classes
            )
            
            mask_in_features = self.maskrcnn_model.roi_heads.mask_predictor.conv5_mask.in_channels
            self.maskrcnn_model.roi_heads.mask_predictor = MaskRCNNPredictor(
                mask_in_features, 256, self.num_classes
            )
            
            # Load state dict
            state = torch.load(self.maskrcnn_path, map_location=self.device)
            if isinstance(state, dict) and 'model' in state:
                state = state['model']
            
            self.maskrcnn_model.load_state_dict(state, strict=False)
            self.maskrcnn_model.to(self.device)
            self.maskrcnn_model.eval()
            
            logger.info(f"Successfully loaded Mask R-CNN model from {self.maskrcnn_path}")
            
        except Exception as e:
            logger.error(f"Failed to load Mask R-CNN model: {e}")
            self.maskrcnn_model = None
            raise RuntimeError(f"Could not load required Mask R-CNN model: {e}") from e
        
        try:
            # Load HNK model
            self.hnk_model = torch.jit.load(self.hnk_path, map_location=self.device)
            logger.info(f"Successfully loaded HNK model from {self.hnk_path}")
        except Exception:
            try:
                self.hnk_model = torch.load(self.hnk_path, map_location=self.device)
                # If a plain state dict or non-callable object is loaded, disable and fallback to heuristics
                if isinstance(self.hnk_model, dict) or not callable(getattr(self.hnk_model, "__call__", None)):
                    logger.warning(
                        "HNK model file appears to be a state dict or non-callable object; "
                        "falling back to heuristic subpart segmentation."
                    )
                    self.hnk_model = None
                else:
                    logger.info(f"Successfully loaded HNK model from {self.hnk_path}")
            except Exception as e:
                logger.error(f"Failed to load HNK model: {e}")
                self.hnk_model = None
    
    def segment_full_sperm(self, frame: np.ndarray) -> List[Dict]:
        """
        Segment full sperm instances using Mask R-CNN
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of segmentation dictionaries
        """
        if self.maskrcnn_model is None:
            return []
        
        try:
            # Convert to tensor (HWC BGR->RGB)
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            img_tensor = img_tensor.to(self.device)
            
            with torch.no_grad():
                predictions = self.maskrcnn_model(img_tensor)[0]
            
            segments = []
            if 'masks' in predictions and 'boxes' in predictions and 'scores' in predictions:
                # Ensure tensors and detach
                pm = predictions['masks']
                pb = predictions['boxes']
                ps = predictions['scores']
                masks = pm.detach().cpu().numpy()
                boxes = pb.detach().cpu().numpy()
                scores = ps.detach().cpu().numpy()
                
                for i in range(len(masks)):
                    if scores[i] > self.threshold:
                        segment = {
                            'mask': masks[i][0],  # Remove batch dimension
                            'bbox': boxes[i].tolist(),
                            'confidence': float(scores[i])
                        }
                        segments.append(segment)
            
            return segments
            
        except Exception as e:
            logger.error(f"Full sperm segmentation failed: {e}")
            return []
    
    def segment_subparts(self, crop_img: np.ndarray, crop_mask: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Segment head, neck, and tail subparts
        
        Args:
            crop_img: Cropped image region
            crop_mask: Binary mask of the region
            
        Returns:
            Dictionary with 'head', 'neck', 'tail' masks
        """
        # If no valid callable model, use heuristic fallback
        if self.hnk_model is None or not callable(getattr(self.hnk_model, "__call__", None)):
            return self._heuristic_subpart_segmentation(crop_mask)
        
        try:
            with torch.no_grad():
                inp = torch.from_numpy(crop_img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                inp = inp.to(self.device)
                
                logits = self.hnk_model(inp)
                if isinstance(logits, (list, tuple)):
                    logits = logits[0]
                
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                cls_map = np.argmax(probs, axis=0).astype(np.uint8)
                
                head = (cls_map == 1).astype(np.uint8)
                neck = (cls_map == 2).astype(np.uint8)
                tail = (cls_map == 3).astype(np.uint8)
                
                return {
                    'head': head,
                    'neck': neck,
                    'tail': tail
                }
                
        except Exception as e:
            logger.error(f"Subpart segmentation failed: {e}")
            return self._heuristic_subpart_segmentation(crop_mask)
    
    def _heuristic_subpart_segmentation(self, binary_mask: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Fallback heuristic segmentation when model is not available
        
        Args:
            binary_mask: Binary mask of sperm
            
        Returns:
            Dictionary with heuristic head, neck, tail masks
        """
        from skimage import measure, morphology
        from skimage.morphology import skeletonize
        
        # Find the most circular region as head
        labeled = measure.label(binary_mask.astype(np.uint8), connectivity=2)
        regions = measure.regionprops(labeled)
        
        if not regions:
            return {'head': np.zeros_like(binary_mask), 
                   'neck': np.zeros_like(binary_mask), 
                   'tail': np.zeros_like(binary_mask)}
        
        # Find most circular region
        best_region = None
        best_circularity = -1.0
        
        for region in regions:
            if region.perimeter > 0:
                circularity = 4.0 * np.pi * region.area / (region.perimeter ** 2)
                if circularity > best_circularity:
                    best_circularity = circularity
                    best_region = region
        
        if best_region is None:
            return {'head': np.zeros_like(binary_mask), 
                   'neck': np.zeros_like(binary_mask), 
                   'tail': np.zeros_like(binary_mask)}
        
        # Create head mask
        head_mask = (labeled == best_region.label).astype(np.uint8)
        
        # Create skeleton for tail
        skeleton = skeletonize(binary_mask.astype(bool)).astype(np.uint8)
        tail_mask = (np.logical_and(skeleton > 0, head_mask == 0)).astype(np.uint8)
        
        # Create neck as boundary region
        head_boundary = morphology.binary_dilation(head_mask, morphology.disk(1)) ^ head_mask.astype(bool)
        neck_mask = np.logical_and(binary_mask > 0, head_boundary).astype(np.uint8)
        neck_mask = morphology.binary_dilation(neck_mask, morphology.disk(1)).astype(np.uint8)
        
        return {
            'head': head_mask,
            'neck': neck_mask,
            'tail': tail_mask
        }
    
    def match_detection_to_segment(self, detection: Dict, segments: List[Dict]) -> Optional[Dict]:
        """
        Match a detection to the best corresponding segmentation
        
        Args:
            detection: Detection dictionary with bbox
            segments: List of segmentation dictionaries
            
        Returns:
            Best matching segment or None
        """
        if not segments:
            return None
        
        best_iou = 0.0
        best_segment = None
        
        for segment in segments:
            iou = self._compute_iou(detection['bbox'], segment['bbox'])
            if iou > best_iou and iou > 0.1:  # Minimum IoU threshold
                best_iou = iou
                best_segment = segment
        
        return best_segment
    
    def _compute_iou(self, box1: List[float], box2: List[float]) -> float:
        """
        Compute IoU between two bounding boxes
        
        Args:
            box1: First bounding box [x1, y1, x2, y2]
            box2: Second bounding box [x1, y1, x2, y2]
            
        Returns:
            IoU value
        """
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
