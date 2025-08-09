#!/usr/bin/env python3
"""
Video Testing Script for Short Video Tagging
Tests your manual tag videos with the loaded models and compares results
"""

import os
import json
import cv2
import librosa
import numpy as np
from PIL import Image
from pathlib import Path
from model_loading_examples import VideoTaggingModels
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VideoProcessor:
    def __init__(self):
        """Initialize the video processor with models"""
        self.models = VideoTaggingModels(device="auto")
        self.load_models()
        
    def load_models(self):
        """Load the required models"""
        try:
            logger.info("Loading models for video processing...")
            self.models.load_clip_model()
            self.models.load_emotion_model()
            # Note: Audio model might need additional setup for classification
            logger.info("✅ Models loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load models: {e}")
            raise

    def extract_frames(self, video_path: str, num_frames: int = 5):
        """Extract frames from video for visual analysis"""
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        if total_frames == 0:
            logger.error(f"Could not read video: {video_path}")
            return []
        
        # Calculate frame indices to extract
        frame_indices = np.linspace(0, total_frames-1, num_frames, dtype=int)
        frames = []
        
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                frames.append(pil_image)
        
        cap.release()
        logger.info(f"Extracted {len(frames)} frames from {video_path}")
        return frames

    def extract_audio(self, video_path: str):
        """Extract audio from video for audio analysis"""
        try:
            # Load audio from video
            audio, sr = librosa.load(video_path, sr=16000)
            logger.info(f"Extracted audio from {video_path}: {len(audio)/sr:.1f}s")
            return audio, sr
        except Exception as e:
            logger.error(f"Failed to extract audio from {video_path}: {e}")
            return None, None

    def analyze_video_visuals(self, frames):
        """Analyze video frames for visual content"""
        if not frames:
            return {}
            
        # Define scene classification queries based on your manual tags
        scene_queries = [
            "indoor scene", "outdoor scene", "studio setting", "stage performance", 
            "nature landscape", "urban city scene", "people dancing", "person singing",
            "cooking food", "sports activity", "close-up face", "group of people",
            "musical instrument", "bright colorful scene", "dark moody scene"
        ]
        
        # Activity queries
        activity_queries = [
            "dancing", "singing", "walking", "cooking", "playing sports",
            "musical performance", "celebration party", "working", "talking"
        ]
        
        # Object detection queries
        object_queries = [
            "musical instrument", "guitar", "piano", "drums", "microphone",
            "car", "building", "tree", "food", "person", "crowd"
        ]
        
        all_results = {"scenes": [], "activities": [], "objects": []}
        
        # Analyze each frame
        for i, frame in enumerate(frames):
            logger.info(f"Analyzing frame {i+1}/{len(frames)}")
            
            # Scene analysis
            scene_results = self.models.analyze_image_clip(frame, scene_queries)
            all_results["scenes"].append(scene_results)
            
            # Activity analysis  
            activity_results = self.models.analyze_image_clip(frame, activity_queries)
            all_results["activities"].append(activity_results)
            
            # Object analysis
            object_results = self.models.analyze_image_clip(frame, object_queries)
            all_results["objects"].append(object_results)
        
        # Average results across frames
        averaged_results = {}
        for category in all_results:
            averaged_results[category] = {}
            if all_results[category]:
                # Get all unique keys
                all_keys = set()
                for frame_result in all_results[category]:
                    all_keys.update(frame_result.keys())
                
                # Average each key
                for key in all_keys:
                    values = [frame_result.get(key, 0) for frame_result in all_results[category]]
                    averaged_results[category][key] = sum(values) / len(values)
        
        return averaged_results

    def analyze_video_emotion(self, video_path: str):
        """Analyze emotion from video context"""
        # For now, analyze based on filename/context
        # In practice, you'd extract speech or analyze facial expressions
        
        filename = Path(video_path).name.lower()
        context_text = ""
        
        if "celebration" in filename or "birthday" in filename or "party" in filename:
            context_text = "Happy celebration with people laughing and having fun"
        elif "dance" in filename or "dancing" in filename:
            context_text = "People dancing energetically with music"
        elif "acoustic" in filename or "guitar" in filename:
            context_text = "Calm acoustic guitar music performance"
        elif "sad" in filename:
            context_text = "Sad and melancholic scene"
        else:
            context_text = "General video content"
        
        # Analyze emotion
        emotion_results = self.models.analyze_emotion(context_text, top_k=5)
        return emotion_results

    def process_video(self, video_path: str, tags_path: str):
        """Process a single video and compare with manual tags"""
        logger.info(f"Processing video: {video_path}")
        
        # Load manual tags
        with open(tags_path, 'r') as f:
            manual_tags = json.load(f)
        
        results = {
            "video_path": video_path,
            "manual_tags": manual_tags,
            "model_predictions": {}
        }
        
        # Extract and analyze frames
        frames = self.extract_frames(video_path)
        if frames:
            visual_analysis = self.analyze_video_visuals(frames)
            results["model_predictions"]["visual"] = visual_analysis
        
        # Analyze emotion
        emotion_analysis = self.analyze_video_emotion(video_path)
        results["model_predictions"]["emotion"] = emotion_analysis
        
        # Extract audio (commented out as it requires actual video files)
        # audio, sr = self.extract_audio(video_path)
        # if audio is not None:
        #     audio_analysis = self.analyze_audio(audio, sr)
        #     results["model_predictions"]["audio"] = audio_analysis
        
        return results

    def compare_predictions_with_tags(self, results):
        """Compare model predictions with manual tags"""
        manual = results["manual_tags"]
        predictions = results["model_predictions"]
        
        comparison = {
            "visual_comparison": {},
            "emotion_comparison": {},
            "summary": {}
        }
        
        # Visual comparison
        if "visual" in predictions:
            visual_pred = predictions["visual"]
            manual_visual = manual["manual_tags"]["visual_tags"]
            
            # Compare scene types
            if "scenes" in visual_pred:
                scene_scores = visual_pred["scenes"]
                predicted_scene = max(scene_scores, key=scene_scores.get)
                manual_scene = manual_visual["scene_type"]
                
                comparison["visual_comparison"]["scene"] = {
                    "manual": manual_scene,
                    "predicted": predicted_scene,
                    "confidence": scene_scores[predicted_scene],
                    "match": manual_scene in predicted_scene.lower()
                }
        
        # Emotion comparison
        if "emotion" in predictions:
            emotion_pred = predictions["emotion"]
            manual_emotion = manual["manual_tags"]["emotion_tags"]["overall_emotion"]
            
            if emotion_pred:
                predicted_emotion = emotion_pred[0]["label"]
                confidence = emotion_pred[0]["score"]
                
                comparison["emotion_comparison"] = {
                    "manual": manual_emotion,
                    "predicted": predicted_emotion,
                    "confidence": confidence,
                    "match": manual_emotion.lower() == predicted_emotion.lower()
                }
        
        return comparison

def main():
    """Main function to test videos with models"""
    processor = VideoProcessor()
    
    # Test directories
    test_dirs = [
        "test_videos/audio_focused",
        "test_videos/visual_focused", 
        "test_videos/emotion_heavy"
    ]
    
    all_results = []
    
    for test_dir in test_dirs:
        test_path = Path(test_dir)
        if not test_path.exists():
            logger.warning(f"Test directory not found: {test_dir}")
            continue
            
        # Find video and tag files
        for tags_file in test_path.glob("*_tags.json"):
            # Look for corresponding video file
            base_name = tags_file.stem.replace("_tags", "")
            
            # Common video extensions
            video_extensions = [".mp4", ".avi", ".mov", ".mkv"]
            video_file = None
            
            for ext in video_extensions:
                potential_video = test_path / f"{base_name}{ext}"
                if potential_video.exists():
                    video_file = potential_video
                    break
            
            if video_file:
                logger.info(f"Found video-tag pair: {video_file} + {tags_file}")
                
                try:
                    # Process the video
                    results = processor.process_video(str(video_file), str(tags_file))
                    
                    # Compare predictions with manual tags
                    comparison = processor.compare_predictions_with_tags(results)
                    results["comparison"] = comparison
                    
                    all_results.append(results)
                    
                    # Print summary for this video
                    print(f"\n{'='*60}")
                    print(f"VIDEO: {video_file.name}")
                    print(f"{'='*60}")
                    
                    if "visual_comparison" in comparison and "scene" in comparison["visual_comparison"]:
                        scene_comp = comparison["visual_comparison"]["scene"]
                        print(f"Scene - Manual: {scene_comp['manual']}, Predicted: {scene_comp['predicted']}")
                        print(f"Scene Match: {scene_comp['match']} (confidence: {scene_comp['confidence']:.3f})")
                    
                    if "emotion_comparison" in comparison:
                        emo_comp = comparison["emotion_comparison"]
                        print(f"Emotion - Manual: {emo_comp['manual']}, Predicted: {emo_comp['predicted']}")
                        print(f"Emotion Match: {emo_comp['match']} (confidence: {emo_comp['confidence']:.3f})")
                    
                except Exception as e:
                    logger.error(f"Failed to process {video_file}: {e}")
            else:
                logger.warning(f"No corresponding video file found for {tags_file}")
    
    # Save results
    output_file = "video_analysis_results.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    logger.info(f"Analysis complete! Results saved to {output_file}")
    print(f"\nProcessed {len(all_results)} videos")

if __name__ == "__main__":
    main()