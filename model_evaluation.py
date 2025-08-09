#!/usr/bin/env python3
"""
HuggingFace Model Evaluation Script for Short Video Tagging
Benchmarks audio, visual, and emotion analysis models
"""

import time
import psutil
import torch
import gc
import csv
import json
from pathlib import Path
from transformers import (
    AutoTokenizer, AutoModel, AutoProcessor, AutoModelForSequenceClassification,
    Wav2Vec2Processor, Wav2Vec2ForCTC,
    CLIPProcessor, CLIPModel,
    ViTImageProcessor, ViTForImageClassification,
    DETPipeline, pipeline
)
from PIL import Image
import numpy as np
import pandas as pd


class ModelBenchmarker:
    def __init__(self):
        self.results = []
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
    
    def measure_memory_usage(self):
        """Get current memory usage in MB"""
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024
    
    def benchmark_model_loading(self, model_name, model_type, load_func):
        """Benchmark model loading time and memory usage"""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        memory_before = self.measure_memory_usage()
        start_time = time.time()
        
        try:
            model, processor = load_func()
            load_time = time.time() - start_time
            memory_after = self.measure_memory_usage()
            memory_usage = memory_after - memory_before
            
            # Test inference time with dummy data
            inference_time = self.test_inference_speed(model, processor, model_type)
            
            result = {
                'model_name': model_name,
                'model_type': model_type,
                'load_time': load_time,
                'memory_usage_mb': memory_usage,
                'inference_time_ms': inference_time,
                'device': self.device,
                'status': 'success'
            }
            
            # Clean up
            del model, processor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        except Exception as e:
            result = {
                'model_name': model_name,
                'model_type': model_type,
                'load_time': None,
                'memory_usage_mb': None,
                'inference_time_ms': None,
                'device': self.device,
                'status': f'error: {str(e)}'
            }
        
        self.results.append(result)
        return result
    
    def test_inference_speed(self, model, processor, model_type):
        """Test inference speed with dummy data"""
        if model_type == 'audio':
            # Create dummy audio data
            dummy_audio = np.random.randn(16000)  # 1 second of audio at 16kHz
            inputs = processor(dummy_audio, sampling_rate=16000, return_tensors="pt")
        elif model_type == 'visual':
            # Create dummy image
            dummy_image = Image.new('RGB', (224, 224), color='red')
            inputs = processor(images=dummy_image, return_tensors="pt")
        elif model_type == 'emotion':
            # Create dummy text
            dummy_text = "This is a test sentence for emotion analysis."
            inputs = processor(dummy_text, return_tensors="pt", truncation=True, padding=True)
        
        # Move to device
        if hasattr(inputs, 'to'):
            inputs = inputs.to(self.device)
        else:
            inputs = {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        
        model.to(self.device)
        model.eval()
        
        # Warm up
        with torch.no_grad():
            _ = model(**inputs)
        
        # Measure inference time
        start_time = time.time()
        with torch.no_grad():
            for _ in range(10):  # Average over 10 runs
                _ = model(**inputs)
        
        avg_inference_time = (time.time() - start_time) / 10 * 1000  # Convert to ms
        return avg_inference_time


def load_wav2vec2():
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")
    return model, processor

def load_ast_model():
    # Using pipeline for simplicity
    pipe = pipeline("audio-classification", model="MIT/ast-finetuned-audioset-10-10-0.4593")
    return pipe.model, pipe.tokenizer

def load_clip_model():
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    return model, processor

def load_vit_model():
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224")
    return model, processor

def load_emotion_distilroberta():
    tokenizer = AutoTokenizer.from_pretrained("j-hartmann/emotion-english-distilroberta-base")
    model = AutoModelForSequenceClassification.from_pretrained("j-hartmann/emotion-english-distilroberta-base")
    return model, tokenizer

def load_goemotion_model():
    tokenizer = AutoTokenizer.from_pretrained("SamLowe/roberta-base-go_emotions")
    model = AutoModelForSequenceClassification.from_pretrained("SamLowe/roberta-base-go_emotions")
    return model, tokenizer


def main():
    benchmarker = ModelBenchmarker()
    
    # Models to evaluate
    models_to_test = [
        # Audio Models
        ("facebook/wav2vec2-base-960h", "audio", load_wav2vec2),
        ("MIT/ast-finetuned-audioset-10-10-0.4593", "audio", load_ast_model),
        
        # Visual Models
        ("openai/clip-vit-base-patch32", "visual", load_clip_model),
        ("google/vit-base-patch16-224", "visual", load_vit_model),
        
        # Emotion Models
        ("j-hartmann/emotion-english-distilroberta-base", "emotion", load_emotion_distilroberta),
        ("SamLowe/roberta-base-go_emotions", "emotion", load_goemotion_model),
    ]
    
    print("Starting model benchmarking...")
    for model_name, model_type, load_func in models_to_test:
        print(f"\nBenchmarking {model_name}...")
        result = benchmarker.benchmark_model_loading(model_name, model_type, load_func)
        print(f"Result: {result['status']}")
        if result['status'] == 'success':
            print(f"Load time: {result['load_time']:.2f}s")
            print(f"Memory usage: {result['memory_usage_mb']:.1f}MB")
            print(f"Inference time: {result['inference_time_ms']:.2f}ms")
    
    # Save results
    df = pd.DataFrame(benchmarker.results)
    df.to_csv('model_benchmark_results.csv', index=False)
    
    with open('model_benchmark_results.json', 'w') as f:
        json.dump(benchmarker.results, f, indent=2)
    
    print(f"\nBenchmarking complete! Results saved to model_benchmark_results.csv")
    print(f"Total models tested: {len(benchmarker.results)}")


if __name__ == "__main__":
    main()