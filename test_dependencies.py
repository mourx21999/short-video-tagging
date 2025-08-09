#!/usr/bin/env python3
"""
Quick test to verify all dependencies are working correctly.
"""

print("🧪 Testing Dependencies")
print("=" * 30)

# Test core imports
try:
    import torch
    print(f"✅ PyTorch {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
except Exception as e:
    print(f"❌ PyTorch failed: {e}")

try:
    import transformers
    print(f"✅ Transformers {transformers.__version__}")
except Exception as e:
    print(f"❌ Transformers failed: {e}")

try:
    from huggingface_hub import __version__
    print(f"✅ HuggingFace Hub {__version__}")
except Exception as e:
    print(f"❌ HuggingFace Hub failed: {e}")

try:
    import librosa
    print(f"✅ Librosa {librosa.__version__}")
except Exception as e:
    print(f"❌ Librosa failed: {e}")

try:
    from PIL import Image
    print(f"✅ Pillow (PIL)")
except Exception as e:
    print(f"❌ Pillow failed: {e}")

try:
    import numpy as np
    print(f"✅ NumPy {np.__version__}")
except Exception as e:
    print(f"❌ NumPy failed: {e}")

try:
    import soundfile as sf
    print(f"✅ SoundFile")
except Exception as e:
    print(f"❌ SoundFile failed: {e}")

print("\n🎉 Dependency check completed!")
print("\n📋 System Ready For:")
print("- Audio processing with librosa")
print("- Image processing with PIL")
print("- Model loading with transformers")
print("- HuggingFace model access")

print("\n💡 Next Steps:")
print("1. Set up HuggingFace authentication")
print("2. Test model loading")
print("3. Run benchmark suite")