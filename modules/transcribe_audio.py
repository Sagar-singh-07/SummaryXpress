import whisper
import torch
from transformers import pipeline

def transcribe_audio(audio_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = whisper.load_model("base").to(device)
    result = model.transcribe(audio_path)

    detected_language = result.get("language", "en")
    transcription = result.get("text", "").strip()

    if not transcription:
        print("⚠️ Empty transcription. Audio might be silent or unclear.")
        return "", detected_language

    print(f"Detected language: {detected_language}")
    print("Original Transcription:\n", transcription)

    # 🔄 Translate to English if not already
    if detected_language != "en":
        try:
            translator = pipeline("translation", model="Helsinki-NLP/opus-mt-mul-en")

            chunk_size = 500  # chars
            chunks = [transcription[i:i + chunk_size] for i in range(0, len(transcription), chunk_size)]

            translated_chunks = []
            for chunk in chunks:
                if chunk.strip():
                    translation = translator(chunk)[0]['translation_text']
                    translated_chunks.append(translation)

            transcription = ' '.join(translated_chunks)
            print("🌐 Translated Transcription:\n", transcription)
        except Exception as e:
            print("❌ Translation failed:", str(e))
            # Proceed with original transcription even if translation fails

    return transcription, detected_language

