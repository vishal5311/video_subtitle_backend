from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import whisper
import subprocess
import uuid
import os
import shutil
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# -----------------------------
# App setup
# -----------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # later restrict to your website domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Load models ONCE
# -----------------------------
print("Loading Whisper...")
whisper_model = whisper.load_model("base")

print("Loading NLLB...")
tokenizer_t = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
model_t = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")

LANG_CODE = {
    "Hindi": "hin_Deva",
    "Tamil": "tam_Taml",
    "Telugu": "tel_Telu"
}

os.makedirs("outputs", exist_ok=True)

# -----------------------------
# Helpers
# -----------------------------
def format_time(seconds):
    ms = int((seconds % 1) * 1000)
    s = int(seconds)
    h = s // 3600
    m = (s % 3600) // 60
    s = s % 60
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

def get_duration(path):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            path
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL
    )
    return float(result.stdout)

# -----------------------------
# MAIN PROCESSING ENDPOINT
# -----------------------------
@app.post("/process-video")
async def process_video(
    video: UploadFile = File(...),
    language: str = Form(...)
):
    job_id = str(uuid.uuid4())

    video_path = f"outputs/{job_id}.mp4"
    audio_path = f"outputs/{job_id}.wav"
    subtitle_path = f"outputs/{job_id}_{language}.srt"

    # Save video
    with open(video_path, "wb") as f:
        shutil.copyfileobj(video.file, f)

    # Extract audio
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-vn", "-acodec", "pcm_s16le",
            audio_path
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    duration = get_duration(video_path)

    # Transcribe
    result = whisper_model.transcribe(audio_path)
    segments = result["segments"]
    detected_lang = result["language"]

    # Subtitle timing (cinema-style)
    MIN_DURATION = 1.2
    GAP_PADDING = 0.15

    srt = ""
    for i, seg in enumerate(segments):
        start = seg["start"]
        end = seg["end"]

        if end - start < MIN_DURATION:
            end = start + MIN_DURATION

        if i < len(segments) - 1:
            end = min(end, segments[i + 1]["start"] - GAP_PADDING)

        inputs = tokenizer_t(seg["text"], return_tensors="pt")
        tokens = model_t.generate(
            **inputs,
            forced_bos_token_id=tokenizer_t.convert_tokens_to_ids(
                LANG_CODE[language]
            ),
            max_length=256
        )

        translated = tokenizer_t.decode(tokens[0], skip_special_tokens=True)

        srt += f"{i+1}\n"
        srt += f"{format_time(start)} --> {format_time(end)}\n"
        srt += f"{translated}\n\n"

    with open(subtitle_path, "w", encoding="utf-8") as f:
        f.write(srt)

    return {
        "job_id": job_id,
        "duration_seconds": duration,
        "detected_language": detected_lang,
        "subtitle_download": f"/download/{job_id}_{language}.srt",
        "audio_download": f"/download/{job_id}.wav"
    }

# -----------------------------
# Download endpoint
# -----------------------------
@app.get("/download/{filename}")
def download(filename: str):
    return FileResponse(
        f"outputs/{filename}",
        filename=filename
    )
