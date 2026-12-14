"""
Complete Sperm Quality Analysis System
Main script to run the enhanced pipeline with all features
"""

import os
import sys
import argparse
import logging
import time
from pathlib import Path
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sperm_pipeline import SpermAnalysisPipeline

def setup_logging(verbose: bool = False):
    """Setup logging configuration"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('sperm_analysis.log')
        ]
    )

def validate_inputs(video_path: str, model_paths: dict) -> bool:
    """Validate input files and model paths"""
    logger = logging.getLogger(__name__)
    
    # Check video file
    if not os.path.exists(video_path):
        logger.error(f"Video file not found: {video_path}")
        return False
    
    # Check model files
    for model_name, model_path in model_paths.items():
        if not os.path.exists(model_path):
            logger.error(f"Model file not found: {model_path}")
            return False
        logger.info(f"✓ {model_name} model: {model_path}")
    
    logger.info(f"✓ Video file: {video_path}")
    return True

def create_output_directory(output_dir: str) -> str:
    """Create output directory with timestamp"""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    full_output_dir = os.path.join(output_dir, f"analysis_{timestamp}")
    os.makedirs(full_output_dir, exist_ok=True)
    return full_output_dir

def run_analysis(video_path: str, output_dir: str, device: str = "cpu", 
                verbose: bool = False, config: dict = None):
    """Run the complete sperm analysis"""
    logger = logging.getLogger(__name__)
    
    # Default configuration
    if config is None:
        config = {
            'frame_skip': 2,
            'morph_every_n': 5,
            'maskrcnn_downscale': 0.5
        }
    
    # Model paths
    base_dir = Path(__file__).resolve().parent
    def configured_path(name: str, default: str) -> str:
        path = Path(os.getenv(name, default))
        return str(path if path.is_absolute() else base_dir / path)
    model_paths = {
        'detection': configured_path('DETECTION_MODEL_PATH', 'detection_best.pt'),
        'maskrcnn': configured_path('MASKRCNN_MODEL_PATH', 'maskrcnn_sperm_latest.pth'),
        'hnk': configured_path('HNK_MODEL_PATH', 'HNT_best.pt')
    }
    
    # Validate inputs
    if not validate_inputs(video_path, model_paths):
        return False
    
    # Create output directory
    full_output_dir = create_output_directory(output_dir)
    logger.info(f"Output directory: {full_output_dir}")
    
    try:
        # Initialize pipeline
        logger.info("Initializing sperm analysis pipeline...")
        pipeline = SpermAnalysisPipeline(
            detection_model_path=model_paths['detection'],
            maskrcnn_model_path=model_paths['maskrcnn'],
            hnk_model_path=model_paths['hnk'],
            device=device,
            frame_skip=config['frame_skip'],
            morph_every_n=config['morph_every_n'],
            maskrcnn_downscale=config['maskrcnn_downscale']
        )
        
        # Progress callback
        def progress_callback(message: str, percent: int):
            logger.info(f"Progress {percent}%: {message}")
        
        # Process video
        logger.info("Starting video analysis...")
        start_time = time.time()
        
        results = pipeline.process_video(
            video_path=video_path,
            output_dir=full_output_dir,
            progress_callback=progress_callback
        )
        
        processing_time = time.time() - start_time
        
        # Print results summary
        analysis_results = results['analysis_results']
        total_sperm = len(analysis_results)
        good_sperm = len([r for r in analysis_results if r['status'] == 'good'])
        defective_sperm = total_sperm - good_sperm
        
        logger.info("="*60)
        logger.info("ANALYSIS COMPLETED SUCCESSFULLY!")
        logger.info("="*60)
        logger.info(f"Processing time: {processing_time:.2f} seconds")
        logger.info(f"Total sperm detected: {total_sperm}")
        logger.info(f"Good quality sperm: {good_sperm} ({good_sperm/total_sperm*100:.1f}%)")
        logger.info(f"Defective sperm: {defective_sperm} ({defective_sperm/total_sperm*100:.1f}%)")
        
        # Print individual results
        if verbose and analysis_results:
            logger.info("\nIndividual sperm analysis:")
            for i, result in enumerate(analysis_results[:10]):  # Show first 10
                logger.info(f"  Sperm {result['sperm_id']}: {result['status']} "
                           f"(Morph: {result['morphology_score']:.2f}, "
                           f"Mot: {result['motility_score']:.2f})")
            
            if len(analysis_results) > 10:
                logger.info(f"  ... and {len(analysis_results) - 10} more")
        
        # Print output files
        output_paths = results['output_paths']
        logger.info(f"\nOutput files saved to: {full_output_dir}")
        for key, path in output_paths.items():
            if path and os.path.exists(path):
                file_size = os.path.getsize(path) / (1024 * 1024)  # MB
                logger.info(f"  {key}: {os.path.basename(path)} ({file_size:.1f} MB)")
        
        # Print video properties
        video_props = results['video_properties']
        logger.info(f"\nVideo properties:")
        logger.info(f"  Frames: {video_props['total_frames']}")
        logger.info(f"  FPS: {video_props['fps']:.1f}")
        logger.info(f"  Resolution: {video_props['width']}x{video_props['height']}")
        
        logger.info("="*60)
        return True
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        if verbose:
            import traceback
            logger.error(traceback.format_exc())
        return False

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(
        description="Sperm Quality Analysis System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_analysis.py video.mp4
  python run_analysis.py video.mp4 --output results --device cuda --verbose
  python run_analysis.py video.mp4 --frame-skip 3 --morph-every 10
        """
    )
    
    parser.add_argument('video', help='Path to input video file')
    parser.add_argument('--output', '-o', default=os.getenv('OUTPUT_DIR', 'outputs'),
                       help='Output directory (default: outputs)')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default=os.getenv('DEVICE', 'cpu'),
                       help='Device to use for inference (default: cpu)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose logging')
    parser.add_argument('--frame-skip', type=int, default=2,
                       help='Process every N frames (default: 2)')
    parser.add_argument('--morph-every', type=int, default=5,
                       help='Compute morphology every N frames (default: 5)')
    parser.add_argument('--downscale', type=float, default=0.5,
                       help='Mask R-CNN downscale factor (default: 0.5)')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    # Configuration
    config = {
        'frame_skip': args.frame_skip,
        'morph_every_n': args.morph_every,
        'maskrcnn_downscale': args.downscale
    }
    
    logger.info("Sperm Quality Analysis System")
    logger.info("="*40)
    logger.info(f"Video: {args.video}")
    logger.info(f"Output: {args.output}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Frame skip: {args.frame_skip}")
    logger.info(f"Morphology every: {args.morph_every} frames")
    logger.info(f"Mask R-CNN downscale: {args.downscale}")
    logger.info("="*40)
    
    # Run analysis
    success = run_analysis(
        video_path=args.video,
        output_dir=args.output,
        device=args.device,
        verbose=args.verbose,
        config=config
    )
    
    if success:
        logger.info("Analysis completed successfully!")
        sys.exit(0)
    else:
        logger.error("Analysis failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
