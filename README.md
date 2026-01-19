# Audio Translator with Whisper

A web application for transcribing audio files using OpenAI's Whisper model, built with FastAPI and a modern web interface.

## Features

- 🎤 Record audio directly from your browser
- 📁 Upload audio files (supports various formats: wav, mp3, m4a, etc.)
- 🔄 Automatic language detection
- ⚡ Fast transcription using Whisper model
- 💻 Modern, responsive web interface

## Setup

### 1. Install System Dependencies

**ffmpeg is required** - Whisper uses ffmpeg to process audio files.

**macOS:**
```bash
brew install ffmpeg
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

**Linux (Fedora/RHEL):**
```bash
sudo dnf install ffmpeg
```

**Windows:**
Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH.

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

**GPU Acceleration (Recommended for Faster Transcription):**

The code automatically detects and uses GPU if available. To enable GPU support:

**NVIDIA GPU (CUDA):**
```bash
# Uninstall CPU-only PyTorch first (optional, but recommended)
pip uninstall torch

# Install PyTorch with CUDA support
# For CUDA 11.8:
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1:
pip install torch --index-url https://download.pytorch.org/whl/cu121

# For CUDA 12.4:
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Find your CUDA version: `nvidia-smi` (look for CUDA Version). See [PyTorch Installation Guide](https://pytorch.org/get-started/locally/) for more options.

**Apple Silicon (M1/M2/M3):**
PyTorch should automatically use MPS (Metal Performance Shaders) if available. No additional installation needed - just ensure you have the latest PyTorch installed.

**Note:** GPU can be 10-50x faster than CPU for transcription!

### 3. Run the FastAPI Server

```bash
python main.py
```

The server will start on `http://localhost:8000`

### 4. Open the Frontend

Open `interface/index.html` in your web browser. You can either:
- Double-click the file to open it in your default browser
- Use a local server (recommended):
  ```bash
  cd interface
  python -m http.server 8080
  ```
  Then navigate to `http://localhost:8080` in your browser

## Usage

1. **Record Audio:**
   - Click "Start Recording" to begin recording from your microphone
   - Click "Stop" when finished
   - The audio will automatically be transcribed

2. **Upload Audio File:**
   - Click "Upload Audio File" and select an audio file
   - The file will be transcribed automatically

## API Endpoints

### POST `/transcribe`
Transcribe an audio file (defaults to English).

**Request:**
- Content-Type: `multipart/form-data`
- Body: `file` (audio file)

**Response:**
```json
{
  "text": "Transcribed text...",
  "language": "en",
  "segments": [...]
}
```

### POST `/transcribe-detect-language`
Transcribe an audio file with automatic language detection.

## Whisper Model Sizes

The default model is `small` which provides a good balance between speed and accuracy. You can change it in `main.py`:

- `tiny` - Fastest, lower accuracy
- `base` - Fast, decent accuracy
- `small` - Good balance (default)
- `medium` - Slower, higher accuracy
- `large` - Best accuracy, requires more memory/GPU

## Troubleshooting

- **Microphone not working:** Check browser permissions for microphone access
- **Transcription taking too long:** Try using a smaller model size or ensure GPU acceleration is enabled
- **CORS errors:** Make sure the frontend is accessing the API from the correct URL (update `API_URL` in `index.html` if needed)

## Notes

- The first transcription may take longer as the Whisper model loads into memory
- Audio files are temporarily saved during processing and then deleted
- For production use, consider:
  - Setting specific CORS origins instead of `*`
  - Adding authentication
  - Using a reverse proxy (nginx)
  - Implementing rate limiting

