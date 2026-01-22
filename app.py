import gradio as gr
import whisper
import subprocess
import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# -----------------------------
# Load models ONCE (important)
# -----------------------------

print("Loading Whisper model...")
whisper_model = whisper.load_model("base")  # CPU safe

print("Loading NLLB translation model...")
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

# -----------------------------
# Utility functions
# -----------------------------

def format_time(seconds):
    ms = int((seconds % 1) * 1000)
    s = int(seconds)
    h = s // 3600
    m = (s % 3600) // 60
    s = s % 60
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

def get_video_duration(video_path):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL
    )
    return float(result.stdout)

# -----------------------------
# Main processing function
# -----------------------------

def process_video(video_path, language):
    if video_path is None:
        return None, None, None

    # 1. Extract audio
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-vn", "-acodec", "pcm_s16le",
            "audio.wav"
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    # 2. Get duration
    duration = get_video_duration(video_path)

    # 3. Transcribe (auto language detect)
    result = whisper_model.transcribe("audio.wav")
    segments = result["segments"]
    detected_lang = result["language"]

    # 4. Cinema-quality subtitle timing rules
    MIN_DURATION = 1.2    # seconds
    GAP_PADDING = 0.15    # seconds

    srt = ""
    for i, seg in enumerate(segments):
        start = seg["start"]
        end = seg["end"]

        if end - start < MIN_DURATION:
            end = start + MIN_DURATION

        if i < len(segments) - 1:
            next_start = segments[i + 1]["start"]
            end = min(end, next_start - GAP_PADDING)

        inputs = tokenizer_t(seg["text"], return_tensors="pt")

        translated_tokens = model_t.generate(
            **inputs,
            forced_bos_token_id=tokenizer_t.convert_tokens_to_ids(
                LANG_CODE[language]
            ),
            max_length=256
        )

        translated_text = tokenizer_t.decode(
            translated_tokens[0],
            skip_special_tokens=True
        )

        srt += f"{i+1}\n"
        srt += f"{format_time(start)} --> {format_time(end)}\n"
        srt += f"{translated_text}\n\n"

    # 5. Save files
    subtitle_path = f"subtitles_{language}.srt"
    with open(subtitle_path, "w", encoding="utf-8") as f:
        f.write(srt)

    return (
        subtitle_path,
        "audio.wav",
        f"Duration: {duration:.2f}s | Detected language: {detected_lang}"
    )

# -----------------------------
# Gradio UI
# -----------------------------

iface = gr.Interface(
    fn=process_video,
    inputs=[
        gr.Video(label="Upload Video"),
        gr.Dropdown(
            ["Hindi", "Tamil", "Telugu"],
            label="Subtitle Output Language"
        )
    ],
    outputs=[
        gr.File(label="Download Subtitles (.srt)"),
        gr.File(label="Download Extracted Audio (.wav)"),
        gr.Textbox(label="Video Info")
    ],
    title="🎬 Video → Cinema-Quality Multilingual Subtitles",
    description="Auto language detection, clean subtitle timing, audio extraction."
)

iface.launch(share=True)
