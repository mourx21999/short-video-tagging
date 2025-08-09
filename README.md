# Short Video Tagging System - HuggingFace Models

This repository contains the research, model selection, and implementation code for a short video tagging system using HuggingFace models.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r model_requirements.txt
```

### 2. Setup HuggingFace Authentication
```bash
python setup_auth.py
```

This will:
- Check if you're already authenticated
- Guide you through getting a HuggingFace token
- Optionally save your token to a `.env` file

### 3. Test Model Loading
```bash
python model_loading_examples.py
```

### 4. Run Benchmarks (Optional)
```bash
python benchmark_models.py
```

## 📁 Project Structure

```
├── model_comparison_matrix.md      # Detailed model comparisons
├── model_selection_report.md       # Final recommendations & analysis  
├── benchmark_models.py            # Performance testing suite
├── model_loading_examples.py      # Implementation examples
├── setup_auth.py                 # Authentication setup helper
├── model_requirements.txt         # Python dependencies
└── README.md                     # This file
```

## 🎯 Selected Models

### Audio Analysis
**MIT/ast-finetuned-audioset-10-10-0.4593**
- 527 AudioSet classes
- State-of-the-art audio classification
- ~86M parameters

### Visual Analysis  
**Dual approach:**
- **openai/clip-vit-base-patch32** - Scene understanding, zero-shot classification
- **facebook/detr-resnet-50** - Object detection with bounding boxes

### Emotion Analysis
**j-hartmann/emotion-english-distilroberta-base**
- 7 emotion classes (joy, sadness, anger, fear, surprise, disgust, neutral)
- 66% accuracy on test data
- Efficient DistilRoBERTa architecture

## 💾 Resource Requirements

- **Memory**: ~1.1GB RAM for all models
- **GPU**: 4GB+ VRAM recommended (optional for CPU inference)
- **Storage**: ~3GB for model downloads

## 🔐 Authentication

### Option 1: Environment Variable
```bash
export HUGGINGFACE_HUB_TOKEN="your_token_here"
```

### Option 2: .env File
Create a `.env` file:
```
HUGGINGFACE_HUB_TOKEN=your_token_here
```

### Option 3: Interactive Login
```bash
huggingface-cli login
```

### Get Your Token
1. Go to https://huggingface.co/settings/tokens
2. Click "New token"
3. Choose "Read" access
4. Copy the token

## 📊 Usage Examples

### Load All Models
```python
from model_loading_examples import VideoTaggingModels

# Initialize model loader
models = VideoTaggingModels(device="auto", use_half_precision=True)

# Load all models
models.load_all_models()
```

### Analyze Image
```python
from PIL import Image

image = Image.open("video_frame.jpg")

# Scene understanding with CLIP
scene_results = models.analyze_image_clip(image, [
    "a person dancing",
    "a music concert", 
    "people having fun"
])

# Object detection with DETR
objects = models.detect_objects(image, confidence_threshold=0.5)
```

### Analyze Audio
```python
# Audio classification
audio_tags = models.analyze_audio("audio_file.wav", top_k=5)
```

### Analyze Emotion
```python
# Emotion analysis from text
emotions = models.analyze_emotion("I'm so excited about this!", top_k=3)
```

## 🧪 Benchmarking

The benchmark script tests:
- **Inference Speed**: Time per prediction
- **Memory Usage**: RAM and VRAM consumption  
- **Model Loading**: Time to initialize models

Results are saved to `benchmark_results.csv`.

## 🔧 Configuration Options

### Device Selection
```python
models = VideoTaggingModels(
    device="cuda",              # "auto", "cuda", or "cpu"
    use_half_precision=True     # 16-bit precision for memory savings
)
```

### Memory Optimization
- Use `use_half_precision=True` to reduce GPU memory usage by ~50%
- Load models individually instead of all at once if memory is limited
- Use CPU inference if GPU memory is insufficient

## 📈 Performance Expectations

### Inference Times (estimated)
- **Audio**: ~200ms per 10-second clip
- **CLIP**: ~50ms per image
- **DETR**: ~100ms per image  
- **Emotion**: ~20ms per text

### Accuracy Expectations
- **Audio**: Depends on AudioSet class relevance
- **CLIP**: Excellent for zero-shot scene classification
- **DETR**: 42.0 mAP on COCO dataset
- **Emotion**: 66% accuracy on balanced test set

## 🚨 Troubleshooting

### Common Issues

**"Authentication failed"**
- Check your HuggingFace token
- Ensure token has "Read" permissions
- Run `python setup_auth.py` again

**"CUDA out of memory"**
- Set `use_half_precision=True`
- Use `device="cpu"`
- Load models individually

**"Model not found"**
- Check internet connection
- Verify HuggingFace authentication
- Some models may require specific permissions

### Getting Help
1. Check the model comparison matrix for alternatives
2. Run `python setup_auth.py` to verify setup
3. Review the benchmark results for performance insights

## 📋 Next Steps

1. **Integration**: Integrate models into your video processing pipeline
2. **Optimization**: Profile and optimize for your specific use case  
3. **Validation**: Test with real video data
4. **Scaling**: Consider batch processing for multiple videos
5. **Monitoring**: Add logging and error handling for production

## 📄 License

This code is provided for research and development purposes. Model licenses vary:
- MIT models: MIT License
- OpenAI models: Check OpenAI's terms
- Facebook models: Check Meta's terms
- Other models: Check individual model cards on HuggingFace