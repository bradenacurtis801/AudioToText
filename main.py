import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import torch
import whisper
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Global model variable
model = None
device = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load the Whisper model
    global model, device
    
    # Detect available device
    if torch.cuda.is_available():
        device = "cuda"
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = "mps"
        print("Apple Silicon GPU (MPS) detected")
    else:
        device = "cpu"
        print("Using CPU (no GPU detected)")
    
    print(f"Loading Whisper model on {device.upper()}...")
    model = whisper.load_model("small", device=device)  # Good balance between speed and accuracy
    print(f"Model loaded successfully on {device.upper()}!")
    yield
    # Shutdown: Clean up if needed
    print("Shutting down...")

app = FastAPI(title="Audio Translator API", lifespan=lifespan)

# Enable CORS for frontend (kept for flexibility)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files from interface directory
app.mount("/static", StaticFiles(directory="interface"), name="static")

@app.get("/")
async def root():
    """Serve the main HTML file"""
    return FileResponse("interface/index.html")

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """
    Transcribe audio file using Whisper.
    Accepts audio files in various formats (wav, mp3, m4a, etc.)
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    # Validate file type
    if not file.content_type or not file.content_type.startswith("audio/"):
        raise HTTPException(status_code=400, detail="File must be an audio file")
    
    # Create temporary file to save uploaded audio
    suffix = Path(file.filename).suffix if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        try:
            # Save uploaded file
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name
            
            # Transcribe audio
            print(f"Transcribing audio file: {file.filename}")
            result = model.transcribe(
                temp_file_path,
                language="en",  # You can remove this to auto-detect language
                beam_size=5
            )
            
            # Clean up temporary file
            os.unlink(temp_file_path)
            
            return JSONResponse({
                "text": result["text"],
                "language": result.get("language", "unknown"),
                "segments": [
                    {
                        "start": seg.get("start"),
                        "end": seg.get("end"),
                        "text": seg.get("text")
                    }
                    for seg in result.get("segments", [])
                ]
            })
            
        except FileNotFoundError as e:
            # Clean up temporary file on error
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
            if "ffmpeg" in str(e).lower():
                raise HTTPException(
                    status_code=500,
                    detail="ffmpeg is required but not found. Please install ffmpeg: brew install ffmpeg (macOS) or apt-get install ffmpeg (Linux)"
                )
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
        except Exception as e:
            # Clean up temporary file on error
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

@app.post("/transcribe-detect-language")
async def transcribe_with_language_detection(file: UploadFile = File(...)):
    """
    Transcribe audio file with automatic language detection.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    if not file.content_type or not file.content_type.startswith("audio/"):
        raise HTTPException(status_code=400, detail="File must be an audio file")
    
    suffix = Path(file.filename).suffix if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        try:
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name
            
            # Transcribe without specifying language (auto-detect)
            result = model.transcribe(temp_file_path, beam_size=5)
            
            os.unlink(temp_file_path)
            
            return JSONResponse({
                "text": result["text"],
                "language": result.get("language", "unknown"),
                "segments": [
                    {
                        "start": seg.get("start"),
                        "end": seg.get("end"),
                        "text": seg.get("text")
                    }
                    for seg in result.get("segments", [])
                ]
            })
            
        except FileNotFoundError as e:
            # Clean up temporary file on error
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
            if "ffmpeg" in str(e).lower():
                raise HTTPException(
                    status_code=500,
                    detail="ffmpeg is required but not found. Please install ffmpeg: brew install ffmpeg (macOS) or apt-get install ffmpeg (Linux)"
                )
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
        except Exception as e:
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8500)
