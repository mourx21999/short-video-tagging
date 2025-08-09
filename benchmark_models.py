#!/usr/bin/env python3
"""
Benchmark script for evaluating HuggingFace models for video tagging pipeline.
Tests inference speed, memory usage, and accuracy on sample data.
"""

import time
import psutil
import torch
import numpy as np
import os
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
import logging
from pathlib import Path
import csv

# Model imports
from transformers import (
    AutoProcessor, AutoModel, AutoTokenizer,
    CLIPProcessor, CLIPModel,
    ViTImageProcessor, ViTForImageClassification,
    DetrImageProcessor, DetrForObjectDetection,
    pipeline
)
from huggingface_hub import login
from PIL import Image
import librosa

# Setup HuggingFace authentication
def setup_auth():
    """Setup HuggingFace authentication"""
    hf_token = os.getenv('HUGGINGFACE_HUB_TOKEN')
    if hf_token:
        try:
            login(token=hf_token)
            return True
        except Exception:
            return False
    return False

# Initialize authentication
_auth_setup = setup_auth()

@dataclass
class BenchmarkResult:
    model_name: str
    task_type: str
    inference_time_ms: float
    memory_usage_mb: float
    peak_memory_mb: float
    accuracy: float = None
    notes: str = ""

class ModelBenchmark:
    """Benchmark suite for video tagging models"""
    
    def __init__(self, device: str = "auto"):
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu"
        self.results: List[BenchmarkResult] = []
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Sample data paths (you'll need to provide these)
        self.sample_image_path = "sample_data/test_frame.jpg"
        self.sample_audio_path = "sample_data/test_audio.wav"
        self.sample_text = "This is a test sentence for emotion analysis."
        
    def measure_memory_usage(self, func, *args, **kwargs) -> Tuple[Any, float, float]:
        """Measure memory usage during function execution"""
        process = psutil.Process()
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Clear cache if using GPU
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        peak_memory = max(initial_memory, final_memory)
        
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB
            peak_memory = max(peak_memory, gpu_memory)
        
        inference_time = (end_time - start_time) * 1000  # ms
        memory_used = final_memory - initial_memory
        
        return result, inference_time, memory_used, peak_memory
    
    def benchmark_audio_models(self):
        """Benchmark audio analysis models"""
        self.logger.info("Benchmarking audio models...")
        
        # MIT AST Model
        try:
            def load_and_infer_ast():
                processor = AutoProcessor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
                model = AutoModel.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
                
                # Load sample audio (16kHz, mono)
                audio, sr = librosa.load(self.sample_audio_path, sr=16000, duration=10)
                inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
                
                with torch.no_grad():
                    outputs = model(**inputs)
                    
                return outputs
            
            result, inf_time, mem_usage, peak_mem = self.measure_memory_usage(load_and_infer_ast)
            
            self.results.append(BenchmarkResult(
                model_name="MIT/ast-finetuned-audioset-10-10-0.4593",
                task_type="audio_classification",
                inference_time_ms=inf_time,
                memory_usage_mb=mem_usage,
                peak_memory_mb=peak_mem,
                notes="AudioSet 527 classes"
            ))
            
        except Exception as e:
            self.logger.error(f"Failed to benchmark AST model: {e}")
    
    def benchmark_visual_models(self):
        """Benchmark visual analysis models"""
        self.logger.info("Benchmarking visual models...")
        
        # CLIP Model
        try:
            def load_and_infer_clip():
                processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                
                image = Image.open(self.sample_image_path)
                text_queries = ["a photo of a cat", "a photo of a dog", "a person dancing"]
                
                inputs = processor(text=text_queries, images=image, return_tensors="pt", padding=True)
                
                with torch.no_grad():
                    outputs = model(**inputs)
                    logits_per_image = outputs.logits_per_image
                    probs = logits_per_image.softmax(dim=1)
                    
                return probs
            
            result, inf_time, mem_usage, peak_mem = self.measure_memory_usage(load_and_infer_clip)
            
            self.results.append(BenchmarkResult(
                model_name="openai/clip-vit-base-patch32",
                task_type="image_text_matching",
                inference_time_ms=inf_time,
                memory_usage_mb=mem_usage,
                peak_memory_mb=peak_mem,
                notes="Zero-shot classification"
            ))
            
        except Exception as e:
            self.logger.error(f"Failed to benchmark CLIP model: {e}")
        
        # DETR Model
        try:
            def load_and_infer_detr():
                processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
                model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")
                
                image = Image.open(self.sample_image_path)
                inputs = processor(images=image, return_tensors="pt")
                
                with torch.no_grad():
                    outputs = model(**inputs)
                    
                # Convert outputs to COCO API format
                target_sizes = torch.tensor([image.size[::-1]])
                results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.9)
                
                return results
            
            result, inf_time, mem_usage, peak_mem = self.measure_memory_usage(load_and_infer_detr)
            
            self.results.append(BenchmarkResult(
                model_name="facebook/detr-resnet-50",
                task_type="object_detection",
                inference_time_ms=inf_time,
                memory_usage_mb=mem_usage,
                peak_memory_mb=peak_mem,
                notes="COCO object detection"
            ))
            
        except Exception as e:
            self.logger.error(f"Failed to benchmark DETR model: {e}")
    
    def benchmark_emotion_models(self):
        """Benchmark emotion analysis models"""
        self.logger.info("Benchmarking emotion models...")
        
        # DistilRoBERTa Emotion Model
        try:
            def load_and_infer_emotion():
                classifier = pipeline("text-classification", 
                                    model="j-hartmann/emotion-english-distilroberta-base",
                                    device=0 if self.device == "cuda" else -1)
                
                result = classifier(self.sample_text)
                return result
            
            result, inf_time, mem_usage, peak_mem = self.measure_memory_usage(load_and_infer_emotion)
            
            self.results.append(BenchmarkResult(
                model_name="j-hartmann/emotion-english-distilroberta-base",
                task_type="emotion_classification",
                inference_time_ms=inf_time,
                memory_usage_mb=mem_usage,
                peak_memory_mb=peak_mem,
                notes="7 emotion classes"
            ))
            
        except Exception as e:
            self.logger.error(f"Failed to benchmark emotion model: {e}")
    
    def run_full_benchmark(self):
        """Run complete benchmark suite"""
        self.logger.info(f"Starting benchmark on device: {self.device}")
        
        # Create sample data directory
        Path("sample_data").mkdir(exist_ok=True)
        
        # Generate sample data if not exists
        self._create_sample_data()
        
        # Run benchmarks
        self.benchmark_audio_models()
        self.benchmark_visual_models()
        self.benchmark_emotion_models()
        
        # Save results
        self.save_results()
        self.print_summary()
    
    def _create_sample_data(self):
        """Create sample data files for testing"""
        # Create sample image
        if not Path(self.sample_image_path).exists():
            sample_image = Image.new('RGB', (224, 224), color='blue')
            sample_image.save(self.sample_image_path)
            self.logger.info(f"Created sample image: {self.sample_image_path}")
        
        # Create sample audio
        if not Path(self.sample_audio_path).exists():
            # Generate 10 seconds of sample audio (sine wave)
            sr = 16000
            duration = 10
            t = np.linspace(0, duration, sr * duration)
            frequency = 440  # A4 note
            audio = 0.3 * np.sin(2 * np.pi * frequency * t)
            
            # Save as WAV (requires soundfile)
            try:
                import soundfile as sf
                sf.write(self.sample_audio_path, audio, sr)
                self.logger.info(f"Created sample audio: {self.sample_audio_path}")
            except ImportError:
                self.logger.warning("soundfile not available, audio benchmarks may fail")
    
    def save_results(self):
        """Save benchmark results to CSV"""
        output_file = "benchmark_results.csv"
        
        with open(output_file, 'w', newline='') as csvfile:
            fieldnames = ['model_name', 'task_type', 'inference_time_ms', 
                         'memory_usage_mb', 'peak_memory_mb', 'accuracy', 'notes']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for result in self.results:
                writer.writerow({
                    'model_name': result.model_name,
                    'task_type': result.task_type,
                    'inference_time_ms': f"{result.inference_time_ms:.2f}",
                    'memory_usage_mb': f"{result.memory_usage_mb:.2f}",
                    'peak_memory_mb': f"{result.peak_memory_mb:.2f}",
                    'accuracy': result.accuracy or "N/A",
                    'notes': result.notes
                })
        
        self.logger.info(f"Results saved to {output_file}")
    
    def print_summary(self):
        """Print benchmark summary"""
        print("\n" + "="*80)
        print("BENCHMARK RESULTS SUMMARY")
        print("="*80)
        
        for result in self.results:
            print(f"\nModel: {result.model_name}")
            print(f"Task: {result.task_type}")
            print(f"Inference Time: {result.inference_time_ms:.2f} ms")
            print(f"Memory Usage: {result.memory_usage_mb:.2f} MB")
            print(f"Peak Memory: {result.peak_memory_mb:.2f} MB")
            if result.accuracy:
                print(f"Accuracy: {result.accuracy:.3f}")
            if result.notes:
                print(f"Notes: {result.notes}")
            print("-" * 40)
        
        # Summary statistics
        total_memory = sum(r.peak_memory_mb for r in self.results)
        avg_inference = np.mean([r.inference_time_ms for r in self.results])
        
        print(f"\nSUMMARY STATISTICS:")
        print(f"Total Peak Memory: {total_memory:.2f} MB")
        print(f"Average Inference Time: {avg_inference:.2f} ms")
        print(f"Total Models Tested: {len(self.results)}")

if __name__ == "__main__":
    # Create benchmark instance
    benchmark = ModelBenchmark(device="auto")
    
    # Run benchmarks
    benchmark.run_full_benchmark()