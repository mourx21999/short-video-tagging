# 📹 Video Collection Checklist - HuggingFace Model Testing

## 🎯 **Target: 15-20 Videos, 30 seconds - 2 minutes each**

### ✅ **Audio-Focused Videos (5 videos)**

**□ Video A1: Clear Music Genre**
- **What to find**: Music video with dominant single genre
- **Suggested search**: "acoustic guitar music" OR "electronic dance music" OR "classical piano"
- **Source**: Pexels, Pixabay
- **Expected tags**: Specific genre, instruments, energetic/calm mood
- **Why important**: Tests music classification accuracy

**□ Video A2: Live Performance**  
- **What to find**: Concert, street performer, or live music
- **Suggested search**: "live concert footage" OR "street musician" OR "band performance"
- **Source**: YouTube (Creative Commons), Archive.org
- **Expected tags**: Live music, crowd noise, multiple instruments
- **Why important**: Tests model with background noise

**□ Video A3: Nature/Environmental Sounds**
- **What to find**: Clear nature sounds (rain, ocean, birds, forest)
- **Suggested search**: "rain sounds video" OR "ocean waves" OR "forest birds"
- **Source**: Pexels, Pixabay, YouTube
- **Expected tags**: Environmental sounds, calm mood, no music
- **Why important**: Tests non-music audio classification

**□ Video A4: Speech-Heavy Content**
- **What to find**: Interview, podcast clip, or presentation
- **Suggested search**: "interview footage" OR "presentation" OR "news clip"
- **Source**: Archive.org, YouTube (CC)
- **Expected tags**: Speech, minimal music, professional audio
- **Why important**: Tests speech vs music detection

**□ Video A5: Mixed Audio (Complex)**
- **What to find**: Movie trailer, advertisement, or music video with dialogue
- **Suggested search**: "movie trailer" OR "commercial advertisement" OR "music video with talking"
- **Source**: YouTube, Archive.org
- **Expected tags**: Music + speech + sound effects
- **Why important**: Tests model with complex audio mixtures

---

### 👁️ **Visual-Focused Videos (5 videos)**

**□ Video V1: People in Motion**
- **What to find**: Dancing, exercising, or active people
- **Suggested search**: "people dancing" OR "workout exercise" OR "running jogging"
- **Source**: Pexels, Pixabay
- **Expected tags**: Person, dancing/sports activity, movement
- **Why important**: Tests human activity recognition

**□ Video V2: Clear Objects/Items**
- **What to find**: Cooking, tools, vehicles, or distinct objects
- **Suggested search**: "cooking food preparation" OR "car driving" OR "tools workshop"
- **Source**: Pexels, Pixabay
- **Expected tags**: Specific objects (car, food, tools), activities
- **Why important**: Tests object detection accuracy

**□ Video V3: Urban/City Scene**
- **What to find**: Street scenes, buildings, traffic, urban life
- **Suggested search**: "city street traffic" OR "urban downtown" OR "busy intersection"
- **Source**: Pexels, Pixabay
- **Expected tags**: Buildings, cars, street, urban environment
- **Why important**: Tests scene classification

**□ Video V4: Nature/Landscape**
- **What to find**: Mountains, beaches, forests, animals in nature
- **Suggested search**: "mountain landscape" OR "beach ocean" OR "forest trees"
- **Source**: Pexels, Pixabay
- **Expected tags**: Natural scenes, possibly animals, outdoor environment
- **Why important**: Tests natural scene recognition

**□ Video V5: Indoor/Close-up Content**
- **What to find**: Indoor scenes, close-up of faces/objects, detailed work
- **Suggested search**: "indoor home" OR "person close up" OR "hands working"
- **Source**: Pexels, Pixabay  
- **Expected tags**: Indoor setting, detailed objects, person close-up
- **Why important**: Tests detailed vs wide scene recognition

---

### 😊 **Emotion-Heavy Videos (5 videos)**

**□ Video E1: Clear Joy/Happiness**
- **What to find**: Celebration, laughter, party, happy children
- **Suggested search**: "birthday celebration" OR "children laughing" OR "wedding happy"
- **Source**: Pexels, Pixabay, YouTube
- **Expected tags**: Joy, high confidence, celebration theme
- **Why important**: Tests obvious positive emotion detection

**□ Video E2: Sad/Melancholic Content**
- **What to find**: Crying, somber scenes, rain, lonely situations
- **Suggested search**: "sad crying" OR "lonely person" OR "melancholic rain"
- **Source**: YouTube (CC), Archive.org
- **Expected tags**: Sadness, possibly neutral, low mood
- **Why important**: Tests negative emotion recognition

**□ Video E3: Surprise/Shock Content**
- **What to find**: Unexpected events, reveals, sudden changes
- **Suggested search**: "surprise reaction" OR "unexpected moment" OR "reveal surprise"
- **Source**: YouTube (CC), TikTok reposts
- **Expected tags**: Surprise, possibly fear, high intensity
- **Why important**: Tests sudden emotion changes

**□ Video E4: Angry/Intense Content**
- **What to find**: Sports intensity, argument scenes, competitive moments
- **Suggested search**: "intense sports moment" OR "competitive game" OR "heated discussion"
- **Source**: Archive.org sports footage, YouTube (CC)
- **Expected tags**: Anger or intense emotion, high confidence
- **Why important**: Tests negative high-energy emotions

**□ Video E5: Neutral/Calm Content**  
- **What to find**: Tutorial, explanation, calm instruction, meditation
- **Suggested search**: "how to tutorial" OR "calm instruction" OR "meditation peaceful"
- **Source**: YouTube (CC), educational content
- **Expected tags**: Neutral, possibly calm, low emotional intensity
- **Why important**: Tests neutral baseline vs emotional content

---

### 🎬 **Mixed/Complex Videos (3-5 videos)**

**□ Video M1: Movie Trailer**
- **What to find**: Film trailer with action, dialogue, and music
- **Suggested search**: "classic movie trailer" OR "film preview"
- **Source**: Archive.org, YouTube (older films)
- **Expected tags**: Complex audio+visual+emotion mix
- **Why important**: Tests all models simultaneously

**□ Video M2: Advertisement/Commercial**
- **What to find**: Product commercial with music, visuals, and emotional appeal
- **Suggested search**: "vintage commercial" OR "product advertisement"
- **Source**: Archive.org, YouTube (CC)
- **Expected tags**: Mixed content, specific products, persuasive emotion
- **Why important**: Tests commercial content recognition

**□ Video M3: Social Media Style Content**
- **What to find**: Vlog-style, phone-recorded, casual content
- **Suggested search**: "vlog style video" OR "phone recorded" OR "casual talking"
- **Source**: TikTok reposts, YouTube shorts (CC)
- **Expected tags**: Casual speech, phone quality, informal setting
- **Why important**: Tests user-generated content

**□ Video M4: Documentary/Educational**
- **What to find**: Documentary clips, educational content, narration with visuals
- **Suggested search**: "documentary nature" OR "educational content" OR "science explanation"
- **Source**: Archive.org, educational YouTube (CC)
- **Expected tags**: Professional narration, educational theme, factual content
- **Why important**: Tests informational content

**□ Video M5: Multi-language or Cultural Content**
- **What to find**: Non-English content, cultural performances, international content
- **Suggested search**: "cultural dance" OR "international music" OR "traditional performance"
- **Source**: Archive.org, international CC content
- **Expected tags**: Cultural themes, possibly non-English speech
- **Why important**: Tests model limitations with diverse content

---

## 🛠️ **Collection Process**

### **For Each Video:**
1. **Download/Save** the video file
2. **Rename** descriptively: `A1_acoustic_guitar_music.mp4`
3. **Create manual tag file**: `A1_acoustic_guitar_music_tags.json`
4. **Watch 2-3 times** and fill out the JSON template
5. **Note special challenges** or interesting aspects

### **Quality Checks:**
- ✅ Video plays properly
- ✅ Audio is clear enough to analyze
- ✅ Duration between 30 seconds - 2 minutes
- ✅ Content is appropriate and legal to use
- ✅ Covers the intended test case

### **File Organization:**
```
test_videos/
├── audio_focused/
│   ├── A1_acoustic_guitar.mp4
│   ├── A1_acoustic_guitar_tags.json
│   └── ...
├── visual_focused/
│   ├── V1_people_dancing.mp4  
│   ├── V1_people_dancing_tags.json
│   └── ...
├── emotion_heavy/
└── mixed_content/
```

## 🎯 **Success Criteria**

**Complete when you have:**
- ✅ 15-20 videos collected across all categories
- ✅ Manual tag JSON file for each video
- ✅ Variety of difficulty levels (easy/medium/hard)
- ✅ Good mix of content types and styles
- ✅ All videos tested to play properly

**Estimated Time**: 3-4 hours total
**Priority**: Complete this before testing the models

Ready to start collecting? Pick a category that interests you most and grab 2-3 videos to get started!