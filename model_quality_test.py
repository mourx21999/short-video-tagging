#!/usr/bin/env python3
"""
Model Quality Testing Script
Tests actual output quality of models with sample data
"""

import torch
import numpy as np
from PIL import Image
from transformers import pipeline
import json
from pathlib import Path


class ModelQualityTester:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.test_results = {}
    
    def test_audio_models(self):
        """Test audio classification models"""
        print("Testing Audio Models...")
        
        # Create synthetic audio data (simulating different types)
        test_cases = {
            "speech": np.random.randn(16000) * 0.1,  # Low amplitude for speech
            "music": np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000)),  # 440Hz tone
            "noise": np.random.randn(16000) * 0.5  # Higher amplitude noise
        }
        
        audio_models = [
            "MIT/ast-finetuned-audioset-10-10-0.4593",
            "facebook/wav2vec2-base-960h"
        ]
        
        for model_name in audio_models:
            print(f"\nTesting {model_name}")
            try:
                if "ast-finetuned" in model_name:
                    classifier = pipeline("audio-classification", model=model_name, device=0 if self.device == "cuda" else -1)
                    
                    for case_name, audio_data in test_cases.items():
                        # AST expects specific sample rate
                        result = classifier({"array": audio_data, "sampling_rate": 16000})
                        top_3 = result[:3] if len(result) >= 3 else result
                        self.test_results[f"{model_name}_{case_name}"] = {
                            "predictions": top_3,
                            "confidence": top_3[0]["score"] if top_3 else 0
                        }
                        print(f"  {case_name}: {top_3[0]['label']} ({top_3[0]['score']:.3f})")
                
                elif "wav2vec2" in model_name:
                    # Wav2Vec2 is for speech recognition, not classification
                    from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
                    
                    processor = Wav2Vec2Processor.from_pretrained(model_name)
                    model = Wav2Vec2ForCTC.from_pretrained(model_name)
                    
                    # Test only with speech-like data
                    inputs = processor(test_cases["speech"], sampling_rate=16000, return_tensors="pt")
                    
                    with torch.no_grad():
                        logits = model(inputs.input_values).logits
                    
                    predicted_ids = torch.argmax(logits, dim=-1)
                    transcription = processor.batch_decode(predicted_ids)[0]
                    
                    self.test_results[f"{model_name}_speech"] = {
                        "transcription": transcription,
                        "confidence": "N/A (speech recognition)"
                    }
                    print(f"  Speech transcription: {transcription[:50]}...")
                    
            except Exception as e:
                print(f"  Error testing {model_name}: {str(e)}")
                self.test_results[f"{model_name}_error"] = str(e)
    
    def test_visual_models(self):
        """Test visual analysis models"""
        print("\nTesting Visual Models...")
        
        # Create test images
        test_images = {
            "red_square": Image.new('RGB', (224, 224), color='red'),
            "blue_gradient": self.create_gradient_image(),
            "random_pattern": self.create_random_image()
        }
        
        visual_models = [
            "openai/clip-vit-base-patch32",
            "google/vit-base-patch16-224"
        ]
        
        for model_name in visual_models:
            print(f"\nTesting {model_name}")
            try:
                if "clip" in model_name:
                    # CLIP requires text prompts for classification
                    from transformers import CLIPProcessor, CLIPModel
                    
                    processor = CLIPProcessor.from_pretrained(model_name)
                    model = CLIPModel.from_pretrained(model_name)
                    
                    text_prompts = ["a red color", "a blue color", "a pattern", "noise", "geometric shape"]
                    
                    for img_name, image in test_images.items():
                        inputs = processor(text=text_prompts, images=image, return_tensors="pt", padding=True)
                        
                        with torch.no_grad():
                            outputs = model(**inputs)
                            logits_per_image = outputs.logits_per_image
                            probs = logits_per_image.softmax(dim=1)
                        
                        predictions = [(text_prompts[i], probs[0][i].item()) for i in range(len(text_prompts))]
                        predictions.sort(key=lambda x: x[1], reverse=True)
                        
                        self.test_results[f"{model_name}_{img_name}"] = {
                            "predictions": predictions[:3],
                            "confidence": predictions[0][1]
                        }
                        print(f"  {img_name}: {predictions[0][0]} ({predictions[0][1]:.3f})")
                
                elif "vit" in model_name:
                    classifier = pipeline("image-classification", model=model_name, device=0 if self.device == "cuda" else -1)
                    
                    for img_name, image in test_images.items():
                        result = classifier(image)
                        top_3 = result[:3] if len(result) >= 3 else result
                        self.test_results[f"{model_name}_{img_name}"] = {
                            "predictions": [(r["label"], r["score"]) for r in top_3],
                            "confidence": top_3[0]["score"]
                        }
                        print(f"  {img_name}: {top_3[0]['label']} ({top_3[0]['score']:.3f})")
                        
            except Exception as e:
                print(f"  Error testing {model_name}: {str(e)}")
                self.test_results[f"{model_name}_error"] = str(e)
    
    def test_emotion_models(self):
        """Test emotion analysis models"""
        print("\nTesting Emotion Models...")
        
        test_texts = {
            "happy": "I'm so excited and happy about this wonderful day!",
            "sad": "I feel really down and disappointed about everything.",
            "angry": "This is absolutely frustrating and makes me furious!",
            "neutral": "The weather is partly cloudy today with a chance of rain.",
            "fear": "I'm terrified and worried about what might happen next."
        }
        
        emotion_models = [
            "j-hartmann/emotion-english-distilroberta-base",
            "SamLowe/roberta-base-go_emotions",
            "cardiffnlp/twitter-roberta-base-emotion",
            "nateraw/bert-base-uncased-emotion"
        ]
        
        for model_name in emotion_models:
            print(f"\nTesting {model_name}")
            try:
                classifier = pipeline("text-classification", model=model_name, device=0 if self.device == "cuda" else -1)
                
                for text_type, text in test_texts.items():
                    result = classifier(text)
                    if isinstance(result, list) and len(result) > 0:
                        # Handle multi-label case
                        if isinstance(result[0], list):
                            result = result[0]
                        
                        top_prediction = max(result, key=lambda x: x['score'])
                        self.test_results[f"{model_name}_{text_type}"] = {
                            "prediction": top_prediction['label'],
                            "confidence": top_prediction['score'],
                            "all_predictions": result[:3] if len(result) >= 3 else result
                        }
                        print(f"  {text_type}: {top_prediction['label']} ({top_prediction['score']:.3f})")
                    
            except Exception as e:
                print(f"  Error testing {model_name}: {str(e)}")
                self.test_results[f"{model_name}_error"] = str(e)
    
    def create_gradient_image(self):
        """Create a blue gradient image"""
        img_array = np.zeros((224, 224, 3), dtype=np.uint8)
        for i in range(224):
            img_array[:, i, 2] = int(255 * i / 224)  # Blue channel gradient
        return Image.fromarray(img_array)
    
    def create_random_image(self):
        """Create a random pattern image"""
        img_array = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        return Image.fromarray(img_array)
    
    def save_results(self):
        """Save test results to file"""
        with open('model_quality_results.json', 'w') as f:
            json.dump(self.test_results, f, indent=2, default=str)
        print(f"\nQuality test results saved to model_quality_results.json")


def main():
    tester = ModelQualityTester()
    
    print("Starting model quality testing...")
    print(f"Using device: {tester.device}")
    
    # Test each category
    tester.test_audio_models()
    tester.test_visual_models()
    tester.test_emotion_models()
    
    # Save results
    tester.save_results()
    
    print("\nQuality testing complete!")


if __name__ == "__main__":
    main()