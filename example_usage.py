"""
Example usage of the Sperm Quality Analysis Pipeline
Demonstrates how to use the modular pipeline for video analysis
"""

import os
import sys
import logging
from sperm_pipeline import SpermAnalysisPipeline

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    """Main example function"""
    
    # Model paths
    detection_model_path = r"C:\Users\gopia\Downloads\sperm-quality-app\detection_best.pt"
    maskrcnn_model_path = r"C:\Users\gopia\Downloads\sperm-quality-app\maskrcnn_sperm_latest.pth"
    hnk_model_path = r"C:\Users\gopia\Downloads\sperm-quality-app\HNT_best.pt"
    
    # Check if model files exist
    for model_path in [detection_model_path, maskrcnn_model_path, hnk_model_path]:
        if not os.path.exists(model_path):
            logger.error(f"Model file not found: {model_path}")
            return
    
    # Initialize pipeline
    logger.info("Initializing sperm analysis pipeline...")
    try:
        pipeline = SpermAnalysisPipeline(
            detection_model_path=detection_model_path,
            maskrcnn_model_path=maskrcnn_model_path,
            hnk_model_path=hnk_model_path,
            device="cpu",  # Change to "cuda" if GPU available
            frame_skip=2,  # Process every 2nd frame for speed
            morph_every_n=5,  # Compute morphology every 5 frames
            maskrcnn_downscale=0.5  # Downscale for Mask R-CNN for speed
        )
        logger.info("Pipeline initialized successfully!")
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}")
        return
    
    # Example video path (replace with your video)
    video_path = r"C:\Users\gopia\Downloads\sperm-quality-app\8_12.02.21_minor drift_HH (online-video-cutter.com).mp4"
    output_dir = "example_output"
    
    if not os.path.exists(video_path):
        logger.error(f"Video file not found: {video_path}")
        return
    
    # Progress callback function
    def progress_callback(message: str, percent: int):
        logger.info(f"Progress {percent}%: {message}")
    
    # Process video
    logger.info(f"Processing video: {video_path}")
    try:
        results = pipeline.process_video(video_path, output_dir, progress_callback)
        
        logger.info("Analysis completed successfully!")
        logger.info(f"Results saved to: {output_dir}")
        
        # Print summary
        analysis_results = results['analysis_results']
        total_sperm = len(analysis_results)
        good_sperm = len([r for r in analysis_results if r['status'] == 'good'])
        
        logger.info(f"Total sperm detected: {total_sperm}")
        logger.info(f"Good quality sperm: {good_sperm} ({good_sperm/total_sperm*100:.1f}%)")
        
        # Print individual results
        logger.info("\nIndividual sperm analysis:")
        for result in analysis_results[:10]:  # Show first 10
            logger.info(f"Sperm ID {result['sperm_id']}: {result['status']} "
                       f"(Morph: {result['morphology_score']:.2f}, "
                       f"Mot: {result['motility_score']:.2f})")
        
        if len(analysis_results) > 10:
            logger.info(f"... and {len(analysis_results) - 10} more")
        
        # Print output files
        output_paths = results['output_paths']
        logger.info(f"\nOutput files:")
        for key, path in output_paths.items():
            if path and os.path.exists(path):
                logger.info(f"  {key}: {path}")
        
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        return

def analyze_single_frame_example():
    """Example of analyzing a single frame"""
    from sperm_pipeline import SpermDetector, SpermSegmentation, MorphologyAnalyzer
    import cv2
    import numpy as np
    
    logger.info("Single frame analysis example...")
    
    # Initialize components
    detector = SpermDetector(
        r"C:\Users\gopia\Downloads\sperm-quality-app\detection_best.pt",
        device="cpu"
    )
    
    segmenter = SpermSegmentation(
        r"C:\Users\gopia\Downloads\sperm-quality-app\maskrcnn_sperm_latest.pth",
        r"C:\Users\gopia\Downloads\sperm-quality-app\HNT_best.pt",
        device="cpu"
    )
    
    morphology_analyzer = MorphologyAnalyzer()
    
    # Load a test image (replace with your image path)
    image_path = "test_image.jpg"  # Replace with actual image path
    if not os.path.exists(image_path):
        logger.warning(f"Test image not found: {image_path}")
        return
    
    # Load and process image
    frame = cv2.imread(image_path)
    if frame is None:
        logger.error("Failed to load image")
        return
    
    # Detect sperm
    detections = detector.detect_and_track(frame)
    logger.info(f"Detected {len(detections)} sperm")
    
    # Segment full sperm
    segments = segmenter.segment_full_sperm(frame)
    logger.info(f"Segmented {len(segments)} sperm")
    
    # Analyze morphology for each detection
    for i, detection in enumerate(detections):
        # Find matching segment
        segment = segmenter.match_detection_to_segment(detection, segments)
        if segment is None:
            continue
        
        # Crop region
        bbox = segment['bbox']
        x1, y1, x2, y2 = [int(coord) for coord in bbox]
        crop_img = frame[y1:y2, x1:x2]
        crop_mask = segment['mask'][y1:y2, x1:x2]
        
        # Segment subparts
        subparts = segmenter.segment_subparts(crop_img, crop_mask)
        
        # Analyze morphology
        morph_result = morphology_analyzer.analyze_morphology(
            subparts['head'], subparts['neck'], subparts['tail']
        )
        
        logger.info(f"Detection {i}: {morph_result['status']} "
                   f"(score: {morph_result['score']:.2f})")

if __name__ == "__main__":
    # Run main example
    main()
    
    # Uncomment to run single frame example
    # analyze_single_frame_example()

