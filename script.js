class VideoTaggingApp {
    constructor() {
        this.videos = JSON.parse(localStorage.getItem('taggedVideos')) || [];
        this.currentVideo = null;
        this.initializeElements();
        this.bindEvents();
        this.loadVideoLibrary();
    }

    initializeElements() {
        this.videoInput = document.getElementById('videoInput');
        this.videoPlayer = document.getElementById('videoPlayer');
        this.tagInput = document.getElementById('tagInput');
        this.addTagsBtn = document.getElementById('addTagsBtn');
        this.tagsList = document.getElementById('tagsList');
        this.videoGrid = document.getElementById('videoGrid');
        this.uploadArea = document.querySelector('.upload-area');
    }

    bindEvents() {
        this.videoInput.addEventListener('change', this.handleVideoUpload.bind(this));
        this.addTagsBtn.addEventListener('click', this.addTags.bind(this));
        this.tagInput.addEventListener('keypress', this.handleTagInputKeypress.bind(this));
        
        // Drag and drop functionality
        this.uploadArea.addEventListener('dragover', this.handleDragOver.bind(this));
        this.uploadArea.addEventListener('drop', this.handleDrop.bind(this));
        this.uploadArea.addEventListener('dragleave', this.handleDragLeave.bind(this));
    }

    handleDragOver(e) {
        e.preventDefault();
        this.uploadArea.style.backgroundColor = '#e8ebff';
    }

    handleDragLeave(e) {
        e.preventDefault();
        this.uploadArea.style.backgroundColor = '#f8f9ff';
    }

    handleDrop(e) {
        e.preventDefault();
        this.uploadArea.style.backgroundColor = '#f8f9ff';
        
        const files = Array.from(e.dataTransfer.files);
        const videoFiles = files.filter(file => file.type.startsWith('video/'));
        
        if (videoFiles.length > 0) {
            this.processVideoFiles(videoFiles);
        }
    }

    handleVideoUpload(e) {
        const files = Array.from(e.target.files);
        this.processVideoFiles(files);
    }

    processVideoFiles(files) {
        files.forEach(file => {
            const videoData = {
                id: Date.now() + Math.random(),
                name: file.name,
                file: file,
                tags: [],
                url: URL.createObjectURL(file),
                uploadDate: new Date().toISOString()
            };
            
            this.videos.push(videoData);
            this.saveToLocalStorage();
        });
        
        this.loadVideoLibrary();
        
        // Load the first video if none is currently selected
        if (!this.currentVideo && files.length > 0) {
            this.loadVideo(this.videos[this.videos.length - 1]);
        }
    }

    loadVideo(videoData) {
        this.currentVideo = videoData;
        this.videoPlayer.src = videoData.url;
        this.videoPlayer.style.display = 'block';
        this.displayCurrentTags();
    }

    handleTagInputKeypress(e) {
        if (e.key === 'Enter') {
            this.addTags();
        }
    }

    addTags() {
        if (!this.currentVideo) {
            alert('Please select a video first');
            return;
        }

        const tagText = this.tagInput.value.trim();
        if (!tagText) return;

        const newTags = tagText
            .split(',')
            .map(tag => tag.trim())
            .filter(tag => tag && !this.currentVideo.tags.includes(tag));

        this.currentVideo.tags.push(...newTags);
        this.tagInput.value = '';
        this.displayCurrentTags();
        this.saveToLocalStorage();
        this.loadVideoLibrary(); // Refresh library to show updated tags
    }

    displayCurrentTags() {
        if (!this.currentVideo) {
            this.tagsList.innerHTML = '<p>No video selected</p>';
            return;
        }

        this.tagsList.innerHTML = this.currentVideo.tags
            .map(tag => `
                <span class="tag">
                    ${tag}
                    <button class="tag-remove" onclick="app.removeTag('${tag}')">×</button>
                </span>
            `).join('');
    }

    removeTag(tagToRemove) {
        if (!this.currentVideo) return;

        this.currentVideo.tags = this.currentVideo.tags.filter(tag => tag !== tagToRemove);
        this.displayCurrentTags();
        this.saveToLocalStorage();
        this.loadVideoLibrary();
    }

    loadVideoLibrary() {
        this.videoGrid.innerHTML = this.videos
            .map(video => `
                <div class="video-item" onclick="app.loadVideo(app.getVideoById('${video.id}'))">
                    <div class="video-thumbnail">📹</div>
                    <div class="video-info">
                        <h4>${this.truncateText(video.name, 30)}</h4>
                        <div class="video-tags">
                            ${video.tags.map(tag => `<span class="tag">${tag}</span>`).join('')}
                        </div>
                    </div>
                </div>
            `).join('');
    }

    getVideoById(id) {
        return this.videos.find(video => video.id == id);
    }

    truncateText(text, maxLength) {
        return text.length > maxLength ? text.substring(0, maxLength) + '...' : text;
    }

    saveToLocalStorage() {
        // Save videos without the file object to avoid circular reference
        const videosToSave = this.videos.map(video => ({
            id: video.id,
            name: video.name,
            tags: video.tags,
            url: video.url,
            uploadDate: video.uploadDate
        }));
        localStorage.setItem('taggedVideos', JSON.stringify(videosToSave));
    }

    // Search functionality
    searchVideos(query) {
        const searchTerm = query.toLowerCase();
        return this.videos.filter(video => 
            video.name.toLowerCase().includes(searchTerm) ||
            video.tags.some(tag => tag.toLowerCase().includes(searchTerm))
        );
    }

    // Export functionality
    exportTags() {
        const exportData = this.videos.map(video => ({
            name: video.name,
            tags: video.tags,
            uploadDate: video.uploadDate
        }));
        
        const dataStr = JSON.stringify(exportData, null, 2);
        const dataBlob = new Blob([dataStr], {type: 'application/json'});
        
        const link = document.createElement('a');
        link.href = URL.createObjectURL(dataBlob);
        link.download = 'video-tags-export.json';
        link.click();
    }
}

// Initialize the app
const app = new VideoTaggingApp();

// Add export button functionality
document.addEventListener('DOMContentLoaded', function() {
    // Add export button to header if it doesn't exist
    const header = document.querySelector('header');
    if (!document.getElementById('exportBtn')) {
        const exportBtn = document.createElement('button');
        exportBtn.id = 'exportBtn';
        exportBtn.textContent = 'Export Tags';
        exportBtn.style.cssText = `
            margin-top: 20px;
            padding: 10px 20px;
            background: rgba(255,255,255,0.2);
            border: 2px solid white;
            color: white;
            border-radius: 5px;
            cursor: pointer;
            font-size: 1rem;
        `;
        exportBtn.onclick = () => app.exportTags();
        header.appendChild(exportBtn);
    }
});