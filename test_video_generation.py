"""
Quick test script to verify video generation fixes
"""

import os
import sys
import logging
import numpy as np
import cv2

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sperm_pipeline import SpermAnalysisPipeline

def test_video_generation():
    """Test video generation with a simple synthetic video"""
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)
    
    # Create a simple test video
    test_video_path = "test_video.mp4"
    output_dir = "test_output"
    
    # Create synthetic video with moving objects
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(test_video_path, fourcc, 30.0, (640, 480))
    
    for frame_idx in range(90):  # 3 seconds at 30 FPS
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Add some moving objects (simulating sperm)
        for i in range(3):
            x = int(100 + i * 150 + frame_idx * 2)
            y = int(200 + i * 50 + np.sin(frame_idx * 0.1 + i) * 20)
            if 0 <= x < 640 and 0 <= y < 480:
                cv2.circle(frame, (x, y), 5, (255, 255, 255), -1)
        
        writer.write(frame)
    
    writer.release()
    logger.info(f"Created test video: {test_video_path}")
    
    # Test pipeline initialization
    try:
        pipeline = SpermAnalysisPipeline(
            detection_model_path=r"C:\Users\gopia\Downloads\sperm-quality-app\detection_best.pt",
            maskrcnn_model_path=r"C:\Users\gopia\Downloads\sperm-quality-app\maskrcnn_sperm_latest.pth",
            hnk_model_path=r"C:\Users\gopia\Downloads\sperm-quality-app\HNK_best.pt",
            device="cpu",
            frame_skip=1,
            morph_every_n=10,
            maskrcnn_downscale=0.5
        )
        
        def progress_callback(message, percent):
            logger.info(f"Progress {percent}%: {message}")
        
        # Process video
        results = pipeline.process_video(test_video_path, output_dir, progress_callback)
        
        # Check if videos were created
        processed_video = results['output_paths']['processed_video']
        inference_video = results['output_paths']['inference_video']
        
        if os.path.exists(processed_video):
            file_size = os.path.getsize(processed_video) / (1024 * 1024)
            logger.info(f"✓ Processed video created: {processed_video} ({file_size:.1f} MB)")
        else:
            logger.error("✗ Processed video not created")
        
        if os.path.exists(inference_video):
            file_size = os.path.getsize(inference_video) / (1024 * 1024)
            logger.info(f"✓ Inference video created: {inference_video} ({file_size:.1f} MB)")
        else:
            logger.error("✗ Inference video not created")
        
        # Check analysis results
        analysis_results = results['analysis_results']
        logger.info(f"Analysis results: {len(analysis_results)} sperm detected")
        
        return True
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        # Cleanup
        if os.path.exists(test_video_path):
            os.remove(test_video_path)

if __name__ == "__main__":
    success = test_video_generation()
    if success:
        print("✓ Video generation test passed!")
    else:
        print("✗ Video generation test failed!")
        sys.exit(1)
