#!/usr/bin/env python3
"""
Code snippets for loading selected HuggingFace models for video tagging pipeline.
Contains optimized loading patterns, inference examples, and best practices.
"""

import torch
import os
from transformers import (
    AutoProcessor, AutoModel, AutoTokenizer,
    CLIPProcessor, CLIPModel,
    DetrImageProcessor, DetrForObjectDetection,
    pipeline
)
from huggingface_hub import login
from PIL import Image
import librosa
import numpy as np
from typing import List, Dict, Tuple, Any
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# HuggingFace Authentication
def setup_huggingface_auth():
    """Setup HuggingFace authentication using token from environment or manual input"""
    
    # Try to get token from environment variable
    hf_token = os.getenv('HUGGINGFACE_HUB_TOKEN')
    
    if hf_token:
        logger.info("Using HuggingFace token from environment variable")
        try:
            login(token=hf_token)
            logger.info("✅ HuggingFace authentication successful")
            return True
        except Exception as e:
            logger.error(f"❌ HuggingFace authentication failed: {e}")
            return False
    else:
        logger.warning("⚠️  No HUGGINGFACE_HUB_TOKEN environment variable found")
        logger.info("💡 Set your token with: export HUGGINGFACE_HUB_TOKEN='your_token_here'")
        logger.info("💡 Or get a token at: https://huggingface.co/settings/tokens")
        
        # Try to login interactively if no token found
        try:
            logger.info("Attempting interactive login...")
            login()
            logger.info("✅ HuggingFace authentication successful")
            return True
        except Exception as e:
            logger.warning(f"⚠️  Interactive login failed: {e}")
            logger.info("📝 Continuing without authentication - some models may not be accessible")
            return False

# Initialize authentication on module import
_auth_success = setup_huggingface_auth()

class VideoTaggingModels:
    """Centralized model loading and inference for video tagging pipeline"""
    
    def __init__(self, device: str = "auto", use_half_precision: bool = False):
        """
        Initialize the model loader
        
        Args:
            device: "auto", "cuda", or "cpu"
            use_half_precision: Use 16-bit precision to reduce memory usage
        """
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
        self.use_half_precision = use_half_precision and self.device == "cuda"
        
        logger.info(f"Initializing models on device: {self.device}")
        if self.use_half_precision:
            logger.info("Using half precision (16-bit) for memory optimization")
        
        # Check authentication status
        if not _auth_success:
            logger.warning("⚠️  HuggingFace authentication not successful - some models may not be accessible")
        
        # Model containers
        self.models = {}
        self.processors = {}
        
    def load_audio_model(self) -> None:
        """Load MIT AST model for audio classification"""
        logger.info("Loading AST audio model...")
        
        model_name = "MIT/ast-finetuned-audioset-10-10-0.4593"
        
        try:
            # Load processor and model
            processor = AutoProcessor.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            
            # Move to device and optimize
            model = model.to(self.device)
            if self.use_half_precision:
                model = model.half()
            model.eval()
            
            # Store
            self.processors['audio'] = processor
            self.models['audio'] = model
            
            logger.info(f"✅ AST model loaded successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to load AST model: {e}")
            raise
    
    def load_clip_model(self) -> None:
        """Load CLIP model for scene understanding"""
        logger.info("Loading CLIP model...")
        
        model_name = "openai/clip-vit-base-patch32"
        
        try:
            # Load processor and model
            processor = CLIPProcessor.from_pretrained(model_name)
            model = CLIPModel.from_pretrained(model_name)
            
            # Move to device and optimize
            model = model.to(self.device)
            if self.use_half_precision:
                model = model.half()
            model.eval()
            
            # Store
            self.processors['clip'] = processor
            self.models['clip'] = model
            
            logger.info(f"✅ CLIP model loaded successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to load CLIP model: {e}")
            raise
    
    def load_detr_model(self) -> None:
        """Load DETR model for object detection"""
        logger.info("Loading DETR model...")
        
        model_name = "facebook/detr-resnet-50"
        
        try:
            # Load processor and model
            processor = DetrImageProcessor.from_pretrained(model_name)
            model = DetrForObjectDetection.from_pretrained(model_name)
            
            # Move to device and optimize
            model = model.to(self.device)
            if self.use_half_precision:
                model = model.half()
            model.eval()
            
            # Store
            self.processors['detr'] = processor
            self.models['detr'] = model
            
            logger.info(f"✅ DETR model loaded successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to load DETR model: {e}")
            raise
    
    def load_emotion_model(self) -> None:
        """Load emotion analysis model"""
        logger.info("Loading emotion model...")
        
        model_name = "j-hartmann/emotion-english-distilroberta-base"
        
        try:
            # Create pipeline (handles model loading internally)
            emotion_pipeline = pipeline(
                "text-classification",
                model=model_name,
                device=0 if self.device == "cuda" else -1,
                model_kwargs={"torch_dtype": torch.float16} if self.use_half_precision else {}
            )
            
            # Store
            self.models['emotion'] = emotion_pipeline
            
            logger.info(f"✅ Emotion model loaded successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to load emotion model: {e}")
            raise
    
    def load_all_models(self) -> None:
        """Load all models for the video tagging pipeline"""
        logger.info("Loading all models for video tagging pipeline...")
        
        try:
            self.load_audio_model()
            self.load_clip_model()
            self.load_detr_model()
            self.load_emotion_model()
            
            logger.info("🎉 All models loaded successfully!")
            self.print_memory_usage()
            
        except Exception as e:
            logger.error(f"❌ Failed to load all models: {e}")
            raise
    
    def analyze_audio(self, audio_path: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Analyze audio file for classification
        
        Args:
            audio_path: Path to audio file
            top_k: Return top k predictions
            
        Returns:
            List of predictions with labels and scores
        """
        if 'audio' not in self.models:
            raise ValueError("Audio model not loaded. Call load_audio_model() first.")
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=16000)
        
        # Process
        inputs = self.processors['audio'](audio, sampling_rate=sr, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Inference
        with torch.no_grad():
            outputs = self.models['audio'](**inputs)
            # Note: AST model outputs embeddings, you'd need classification head
            # This is a simplified example
            logits = outputs.last_hidden_state.mean(dim=1)  # Global average pooling
            probabilities = torch.softmax(logits, dim=-1)
            
        # Get top predictions (mock implementation)
        top_indices = torch.topk(probabilities, top_k).indices[0]
        results = []
        for idx in top_indices:
            results.append({
                'label': f'class_{idx.item()}',  # You'd map this to AudioSet labels
                'score': probabilities[0][idx].item()
            })
        
        return results
    
    def analyze_image_clip(self, image: Image.Image, text_queries: List[str]) -> Dict[str, float]:
        """
        Analyze image using CLIP for scene understanding
        
        Args:
            image: PIL Image
            text_queries: List of text descriptions to match against
            
        Returns:
            Dictionary mapping text queries to similarity scores
        """
        if 'clip' not in self.models:
            raise ValueError("CLIP model not loaded. Call load_clip_model() first.")
        
        # Process inputs
        inputs = self.processors['clip'](text=text_queries, images=image, 
                                        return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Inference
        with torch.no_grad():
            outputs = self.models['clip'](**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)[0]
        
        # Return results
        results = {}
        for i, query in enumerate(text_queries):
            results[query] = probs[i].item()
        
        return results
    
    def detect_objects(self, image: Image.Image, confidence_threshold: float = 0.5) -> List[Dict[str, Any]]:
        """
        Detect objects in image using DETR
        
        Args:
            image: PIL Image
            confidence_threshold: Minimum confidence for detections
            
        Returns:
            List of detected objects with bounding boxes and labels
        """
        if 'detr' not in self.models:
            raise ValueError("DETR model not loaded. Call load_detr_model() first.")
        
        # Process input
        inputs = self.processors['detr'](images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Inference
        with torch.no_grad():
            outputs = self.models['detr'](**inputs)
        
        # Post-process
        target_sizes = torch.tensor([image.size[::-1]]).to(self.device)
        results = self.processors['detr'].post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=confidence_threshold
        )[0]
        
        # Format results
        detections = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            detections.append({
                'label': self.models['detr'].config.id2label[label.item()],
                'confidence': score.item(),
                'bbox': box.tolist()  # [x1, y1, x2, y2]
            })
        
        return detections
    
    def analyze_emotion(self, text: str, top_k: int = 3) -> List[Dict[str, float]]:
        """
        Analyze emotion in text
        
        Args:
            text: Text to analyze
            top_k: Return top k emotion predictions
            
        Returns:
            List of emotion predictions with labels and scores
        """
        if 'emotion' not in self.models:
            raise ValueError("Emotion model not loaded. Call load_emotion_model() first.")
        
        # Inference
        results = self.models['emotion'](text, top_k=top_k)
        
        return results
    
    def print_memory_usage(self):
        """Print current memory usage"""
        if torch.cuda.is_available():
            memory_used = torch.cuda.memory_allocated() / 1024**3  # GB
            memory_cached = torch.cuda.memory_reserved() / 1024**3  # GB
            logger.info(f"GPU Memory - Used: {memory_used:.2f}GB, Cached: {memory_cached:.2f}GB")
        
        import psutil
        process = psutil.Process()
        memory_info = process.memory_info()
        logger.info(f"CPU Memory - RSS: {memory_info.rss / 1024**3:.2f}GB")

# Example usage and testing functions
def example_usage():
    """Example of how to use the video tagging models"""
    
    # Initialize model loader
    models = VideoTaggingModels(device="auto", use_half_precision=True)
    
    # Load all models
    models.load_all_models()
    
    # Example image analysis
    image = Image.new('RGB', (224, 224), color='blue')
    
    # CLIP analysis
    scene_queries = [
        "a person dancing",
        "a music concert", 
        "a nature scene",
        "a city street",
        "people having fun"
    ]
    clip_results = models.analyze_image_clip(image, scene_queries)
    print("CLIP Results:", clip_results)
    
    # Object detection
    objects = models.detect_objects(image, confidence_threshold=0.5)
    print("Detected Objects:", objects)
    
    # Emotion analysis
    sample_text = "I'm so excited about this new music video!"
    emotions = models.analyze_emotion(sample_text)
    print("Emotions:", emotions)

def minimal_loading_example():
    """Minimal example for loading individual models"""
    
    # Load only CLIP model
    print("Loading CLIP model...")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    
    # Load only emotion model  
    print("Loading emotion model...")
    emotion_pipeline = pipeline("text-classification", 
                               model="j-hartmann/emotion-english-distilroberta-base")
    
    print("Models loaded successfully!")

if __name__ == "__main__":
    # Run example
    try:
        example_usage()
    except Exception as e:
        logger.error(f"Example failed: {e}")
        logger.info("Trying minimal example...")
        minimal_loading_example()