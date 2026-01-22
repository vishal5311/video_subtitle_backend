from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse
import whisper
import subprocess
import uuid
import os
import shutil
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

app = FastAPI()

# -----------------------------
# Load models ONCE
# -----------------------------
whisper_model = whisper.load_model("base")

tokenizer_t = AutoTokenizer.from_pretrained(
    "facebook/nllb-200-distilled-600M"
)
model_t = AutoModelForSeq2SeqLM.from_pretrained(
    "facebook/nllb-200-distilled-600M"
)

LANG_CODE = {
    "Hindi": "hin_Deva",
    "Tamil": "tam_Taml",
    "Telugu": "tel_Telu"
}

os.makedirs("outputs", exist_ok=True)

# -----------------------------
# Utility
# -----------------------------
def format_time(seconds):
    ms = int((seconds % 1) * 1000)
    s = int(seconds)
    h = s // 3600
    m = (s % 3600) // 60
    s = s % 60
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

# -----------------------------
# MAIN API (used by website)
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
    subprocess.run([
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le",
        audio_path
    ])

    # Transcribe
    result = whisper_model.transcribe(audio_path)
    segments = result["segments"]

    # Build subtitles
    srt = ""
    for i, seg in enumerate(segments):
        inputs = tokenizer_t(seg["text"], return_tensors="pt")
        tokens = model_t.generate(
            **inputs,
            forced_bos_token_id=tokenizer_t.convert_tokens_to_ids(
                LANG_CODE[language]
            )
        )
        translated = tokenizer_t.decode(tokens[0], skip_special_tokens=True)

        srt += f"{i+1}\n"
        srt += f"{format_time(seg['start'])} --> {format_time(seg['end'])}\n"
        srt += f"{translated}\n\n"

    with open(subtitle_path, "w", encoding="utf-8") as f:
        f.write(srt)

    return {
        "job_id": job_id,
        "subtitle_file": f"/download/{job_id}_{language}.srt"
    }

# -----------------------------
# DOWNLOAD ENDPOINT
# -----------------------------
@app.get("/download/{file_name}")
def download(file_name: str):
    return FileResponse(
        f"outputs/{file_name}",
        filename=file_name
    )
