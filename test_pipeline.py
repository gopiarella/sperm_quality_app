"""
Test script for the Sperm Quality Analysis Pipeline
Validates all components and provides performance benchmarks
"""

import os
import sys
import time
import logging
import numpy as np
import cv2
from typing import Dict, List

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sperm_pipeline import (
    SpermDetector, SpermTracker, SpermSegmentation, 
    MorphologyAnalyzer, MotilityAnalyzer, SpermAnalysisPipeline
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PipelineTester:
    """Comprehensive tester for the sperm analysis pipeline"""
    
    def __init__(self):
        self.model_paths = {
            'detection': r"C:\Users\gopia\Downloads\sperm-quality-app\detection_best.pt",
            'maskrcnn': r"C:\Users\gopia\Downloads\sperm-quality-app\maskrcnn_sperm_latest.pth",
            'hnk': r"C:\Users\gopia\Downloads\sperm-quality-app\HNK_best.pt"
        }
        self.test_results = {}
    
    def check_model_files(self) -> bool:
        """Check if all required model files exist"""
        logger.info("Checking model files...")
        
        all_exist = True
        for name, path in self.model_paths.items():
            if os.path.exists(path):
                logger.info(f"✓ {name} model found: {path}")
            else:
                logger.error(f"✗ {name} model not found: {path}")
                all_exist = False
        
        return all_exist
    
    def test_detector(self) -> bool:
        """Test the sperm detector component"""
        logger.info("Testing SpermDetector...")
        
        try:
            detector = SpermDetector(self.model_paths['detection'], device="cpu")
            
            # Create a test frame
            test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            
            # Test detection
            start_time = time.time()
            detections = detector.detect_and_track(test_frame)
            detection_time = time.time() - start_time
            
            logger.info(f"✓ Detector initialized successfully")
            logger.info(f"✓ Detection time: {detection_time:.3f}s")
            logger.info(f"✓ Detections: {len(detections)}")
            
            self.test_results['detector'] = {
                'status': 'passed',
                'detection_time': detection_time,
                'num_detections': len(detections)
            }
            return True
            
        except Exception as e:
            logger.error(f"✗ Detector test failed: {e}")
            self.test_results['detector'] = {'status': 'failed', 'error': str(e)}
            return False
    
    def test_tracker(self) -> bool:
        """Test the sperm tracker component"""
        logger.info("Testing SpermTracker...")
        
        try:
            tracker = SpermTracker()
            
            # Simulate detections over multiple frames
            for frame_idx in range(10):
                # Create mock detections
                detections = [
                    {
                        'bbox': [100 + frame_idx * 5, 100, 120 + frame_idx * 5, 120],
                        'confidence': 0.8,
                        'track_id': None,
                        'center': (110 + frame_idx * 5, 110)
                    }
                ]
                
                trajectories = tracker.update_trajectories(detections)
            
            logger.info(f"✓ Tracker initialized successfully")
            logger.info(f"✓ Trajectories: {len(trajectories)}")
            
            self.test_results['tracker'] = {
                'status': 'passed',
                'num_trajectories': len(trajectories)
            }
            return True
            
        except Exception as e:
            logger.error(f"✗ Tracker test failed: {e}")
            self.test_results['tracker'] = {'status': 'failed', 'error': str(e)}
            return False
    
    def test_segmentation(self) -> bool:
        """Test the segmentation component"""
        logger.info("Testing SpermSegmentation...")
        
        try:
            segmenter = SpermSegmentation(
                self.model_paths['maskrcnn'],
                self.model_paths['hnk'],
                device="cpu"
            )
            
            # Create a test frame
            test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            
            # Test full sperm segmentation
            start_time = time.time()
            segments = segmenter.segment_full_sperm(test_frame)
            segmentation_time = time.time() - start_time
            
            logger.info(f"✓ Segmenter initialized successfully")
            logger.info(f"✓ Segmentation time: {segmentation_time:.3f}s")
            logger.info(f"✓ Segments: {len(segments)}")
            
            # Test subpart segmentation if we have segments
            if segments:
                crop_img = test_frame[100:200, 100:200]
                crop_mask = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
                
                subparts = segmenter.segment_subparts(crop_img, crop_mask)
                logger.info(f"✓ Subpart segmentation: {list(subparts.keys())}")
            
            self.test_results['segmentation'] = {
                'status': 'passed',
                'segmentation_time': segmentation_time,
                'num_segments': len(segments)
            }
            return True
            
        except Exception as e:
            logger.error(f"✗ Segmentation test failed: {e}")
            self.test_results['segmentation'] = {'status': 'failed', 'error': str(e)}
            return False
    
    def test_morphology_analyzer(self) -> bool:
        """Test the morphology analyzer component"""
        logger.info("Testing MorphologyAnalyzer...")
        
        try:
            analyzer = MorphologyAnalyzer()
            
            # Create test masks
            head_mask = np.random.randint(0, 2, (50, 50), dtype=np.uint8)
            neck_mask = np.random.randint(0, 2, (50, 50), dtype=np.uint8)
            tail_mask = np.random.randint(0, 2, (50, 50), dtype=np.uint8)
            
            # Test morphology analysis
            start_time = time.time()
            result = analyzer.analyze_morphology(head_mask, neck_mask, tail_mask)
            analysis_time = time.time() - start_time
            
            logger.info(f"✓ Morphology analyzer initialized successfully")
            logger.info(f"✓ Analysis time: {analysis_time:.3f}s")
            logger.info(f"✓ Status: {result['status']}")
            logger.info(f"✓ Score: {result['score']:.2f}")
            
            self.test_results['morphology'] = {
                'status': 'passed',
                'analysis_time': analysis_time,
                'result_status': result['status'],
                'result_score': result['score']
            }
            return True
            
        except Exception as e:
            logger.error(f"✗ Morphology analyzer test failed: {e}")
            self.test_results['morphology'] = {'status': 'failed', 'error': str(e)}
            return False
    
    def test_motility_analyzer(self) -> bool:
        """Test the motility analyzer component"""
        logger.info("Testing MotilityAnalyzer...")
        
        try:
            analyzer = MotilityAnalyzer()
            
            # Create test trajectory
            trajectory = [
                (0, 100.0, 100.0),
                (1, 105.0, 102.0),
                (2, 110.0, 104.0),
                (3, 115.0, 106.0),
                (4, 120.0, 108.0)
            ]
            
            # Test motility analysis
            start_time = time.time()
            result = analyzer.analyze_motility(trajectory, fps=30.0)
            analysis_time = time.time() - start_time
            
            logger.info(f"✓ Motility analyzer initialized successfully")
            logger.info(f"✓ Analysis time: {analysis_time:.3f}s")
            logger.info(f"✓ Label: {result['label']}")
            logger.info(f"✓ VCL: {result['VCL']:.2f}")
            
            self.test_results['motility'] = {
                'status': 'passed',
                'analysis_time': analysis_time,
                'result_label': result['label'],
                'vcl': result['VCL']
            }
            return True
            
        except Exception as e:
            logger.error(f"✗ Motility analyzer test failed: {e}")
            self.test_results['motility'] = {'status': 'failed', 'error': str(e)}
            return False
    
    def test_full_pipeline(self) -> bool:
        """Test the complete pipeline"""
        logger.info("Testing complete SpermAnalysisPipeline...")
        
        try:
            pipeline = SpermAnalysisPipeline(
                detection_model_path=self.model_paths['detection'],
                maskrcnn_model_path=self.model_paths['maskrcnn'],
                hnk_model_path=self.model_paths['hnk'],
                device="cpu",
                frame_skip=5,  # Process every 5th frame for speed
                morph_every_n=10,
                maskrcnn_downscale=0.5
            )
            
            logger.info("✓ Pipeline initialized successfully")
            
            # Test with a short video if available
            test_video = r"C:\Users\gopia\Downloads\sperm-quality-app\8_12.02.21_minor drift_HH (online-video-cutter.com).mp4"
            if os.path.exists(test_video):
                logger.info("Testing with actual video...")
                
                def progress_callback(message: str, percent: int):
                    logger.info(f"Progress {percent}%: {message}")
                
                start_time = time.time()
                results = pipeline.process_video(test_video, "test_output", progress_callback)
                total_time = time.time() - start_time
                
                logger.info(f"✓ Video processing completed in {total_time:.2f}s")
                logger.info(f"✓ Analysis results: {len(results['analysis_results'])} sperm")
                
                self.test_results['pipeline'] = {
                    'status': 'passed',
                    'processing_time': total_time,
                    'num_sperm': len(results['analysis_results'])
                }
            else:
                logger.warning("Test video not found, skipping full pipeline test")
                self.test_results['pipeline'] = {'status': 'skipped', 'reason': 'no test video'}
            
            return True
            
        except Exception as e:
            logger.error(f"✗ Pipeline test failed: {e}")
            self.test_results['pipeline'] = {'status': 'failed', 'error': str(e)}
            return False
    
    def run_all_tests(self) -> Dict:
        """Run all tests and return results"""
        logger.info("Starting comprehensive pipeline tests...")
        
        # Check model files first
        if not self.check_model_files():
            logger.error("Model files missing, aborting tests")
            return self.test_results
        
        # Run individual component tests
        self.test_detector()
        self.test_tracker()
        self.test_segmentation()
        self.test_morphology_analyzer()
        self.test_motility_analyzer()
        
        # Run full pipeline test
        self.test_full_pipeline()
        
        # Print summary
        self.print_test_summary()
        
        return self.test_results
    
    def print_test_summary(self):
        """Print a summary of all test results"""
        logger.info("\n" + "="*50)
        logger.info("TEST SUMMARY")
        logger.info("="*50)
        
        passed = 0
        failed = 0
        skipped = 0
        
        for component, result in self.test_results.items():
            status = result['status']
            if status == 'passed':
                passed += 1
                logger.info(f"✓ {component.upper()}: PASSED")
            elif status == 'failed':
                failed += 1
                logger.error(f"✗ {component.upper()}: FAILED - {result.get('error', 'Unknown error')}")
            elif status == 'skipped':
                skipped += 1
                logger.warning(f"- {component.upper()}: SKIPPED - {result.get('reason', 'Unknown reason')}")
        
        logger.info("="*50)
        logger.info(f"Total: {passed + failed + skipped} tests")
        logger.info(f"Passed: {passed}")
        logger.info(f"Failed: {failed}")
        logger.info(f"Skipped: {skipped}")
        logger.info("="*50)
        
        if failed == 0:
            logger.info("🎉 All tests passed! Pipeline is ready to use.")
        else:
            logger.error(f"❌ {failed} test(s) failed. Please check the errors above.")

def main():
    """Main test function"""
    tester = PipelineTester()
    results = tester.run_all_tests()
    
    # Return exit code based on results
    failed_tests = sum(1 for r in results.values() if r['status'] == 'failed')
    return 0 if failed_tests == 0 else 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
