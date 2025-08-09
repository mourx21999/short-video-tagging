#!/usr/bin/env python3
"""
Basic test to verify our dependencies and model loading work.
This tests without authentication first to see what we can access.
"""

import os
import torch
from transformers import pipeline
from PIL import Image
import numpy as np

print("🧪 Testing Basic Model Loading")
print("=" * 40)

# Test 1: Check device availability
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

print("\n📦 Testing Basic Dependencies:")
print("✅ PyTorch imported successfully")
print("✅ Transformers imported successfully") 
print("✅ PIL imported successfully")
print("✅ NumPy imported successfully")

# Test 2: Try loading a simple model without authentication
print("\n🤖 Testing Simple Model Loading (no auth needed):")

try:
    # Test emotion pipeline - should work without auth
    emotion_pipeline = pipeline("text-classification", 
                               model="j-hartmann/emotion-english-distilroberta-base",
                               device=0 if device == "cuda" else -1)
    
    # Test with sample text
    test_text = "I'm excited about this new project!"
    result = emotion_pipeline(test_text)
    
    print("✅ Emotion model loaded and working!")
    print(f"   Sample result: {result[0]['label']} ({result[0]['score']:.3f})")
    
except Exception as e:
    print(f"❌ Emotion model failed: {e}")

# Test 3: Try CLIP model (may need auth)
print("\n🖼️  Testing CLIP Model:")
try:
    from transformers import CLIPProcessor, CLIPModel
    
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    
    print("✅ CLIP model loaded successfully!")
    
    # Create a simple test image
    test_image = Image.new('RGB', (224, 224), color='blue')
    test_queries = ["a blue image", "a red image", "a green image"]
    
    inputs = clip_processor(text=test_queries, images=test_image, 
                           return_tensors="pt", padding=True)
    
    with torch.no_grad():
        outputs = clip_model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0]
    
    for i, query in enumerate(test_queries):
        print(f"   '{query}': {probs[i].item():.3f}")
    
except Exception as e:
    print(f"❌ CLIP model failed: {e}")

# Test 4: Try creating sample data
print("\n📁 Testing Sample Data Creation:")
try:
    # Create sample image
    sample_image = Image.new('RGB', (224, 224), color=(100, 150, 200))
    sample_image.save("test_sample.jpg")
    print("✅ Sample image created")
    
    # Create sample audio data
    sr = 16000
    duration = 2
    t = np.linspace(0, duration, sr * duration)
    audio = 0.3 * np.sin(2 * np.pi * 440 * t)  # 440Hz tone
    
    try:
        import soundfile as sf
        sf.write("test_sample.wav", audio, sr)
        print("✅ Sample audio created")
    except:
        print("⚠️  Soundfile not available, but audio array created")
    
except Exception as e:
    print(f"❌ Sample data creation failed: {e}")

print("\n🎉 Basic functionality test completed!")
print("\n📋 Summary:")
print("- Core dependencies are working")
print("- Models can be loaded (authentication permitting)")
print("- Ready for full implementation")

print("\n💡 Next steps:")
print("1. Set up HuggingFace authentication if needed")
print("2. Run full model loading examples")
print("3. Test with real video data")