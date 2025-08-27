from flask import Flask, request, render_template, send_file
import os
from modules.setup import setup_nltk_resources, suppress_warnings
from modules.download_audio import download_audio_from_youtube
from modules.transcribe_audio import transcribe_audio
from modules.summarize_text import summarize_text
from modules.ner import perform_ner
from modules.keyword_extraction import extract_keywords
from modules.topic_modeling import preprocess_and_split, build_lda_model, print_and_save_topics

app = Flask(__name__)
app.secret_key = '8279e41d8cd98769c60ca71dee570e930f4c8cbf3048be85f8379d0648f7285f'

# Output directory
output_dir = "data/output"
os.makedirs(output_dir, exist_ok=True)

# Cleanup old files before processing new input
def clear_old_results():
    files = [
        "transcription.txt", "summary.txt", "entities.txt",
        "keywords.txt", "topics.txt", "conclusion.txt",
        "key_points.txt", "podcast_audio.mp3"
    ]
    for file_name in files:
        file_path = os.path.join(output_dir, file_name)
        if os.path.exists(file_path):
            os.remove(file_path)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_podcast():
    setup_nltk_resources()
    suppress_warnings()

    youtube_url = request.form['youtube_url']

    if youtube_url:
        try:
            clear_old_results()

            # Step 1: Download YouTube audio
            download_audio_from_youtube(youtube_url)
            audio_path = os.path.join(output_dir, "podcast_audio.mp3")

            # Step 2: Transcription
            transcription, detected_language = transcribe_audio(audio_path)
            with open(os.path.join(output_dir, "transcription.txt"), "w", encoding="utf-8") as f:
                f.write(f"Detected Language: {detected_language}\n\n")
                f.write(transcription)

            # Step 3: Summarization
            final_summary, conclusion, key_points = summarize_text(transcription)
            with open(os.path.join(output_dir, "summary.txt"), "w", encoding="utf-8") as f:
                f.write(final_summary)
            with open(os.path.join(output_dir, "conclusion.txt"), "w", encoding="utf-8") as f:
                f.write(conclusion)
            with open(os.path.join(output_dir, "key_points.txt"), "w", encoding="utf-8") as f:
                for point in key_points or []:
                    f.write(f"{point}\n")

            # Step 4: Named Entity Recognition
            entities = perform_ner(transcription)
            with open(os.path.join(output_dir, "entities.txt"), "w", encoding="utf-8") as f:
                for entity in entities or []:
                    if len(entity) >= 2:
                        f.write(f"Entity: {entity[0]}, Label: {entity[1]}\n")

            # Step 5: Keyword Extraction
            keywords = extract_keywords(transcription)
            with open(os.path.join(output_dir, "keywords.txt"), "w", encoding="utf-8") as f:
                for keyword in keywords or []:
                    if len(keyword) >= 2:
                        f.write(f"{keyword[0]}: {keyword[1]}\n")

            # Step 6: Topic Modeling
            topics = "ℹ️ Not enough content for topic modeling."
            try:
                if transcription and len(transcription.split()) >= 100:
                    processed_text = preprocess_and_split(transcription)
                    lda_model = build_lda_model(processed_text)
                    print_and_save_topics(lda_model, num_words=3, output_file="topics.txt", output_dir=output_dir)
                    with open(os.path.join(output_dir, "topics.txt"), "r", encoding="utf-8") as f:
                        topics = f.read()
                else:
                    with open(os.path.join(output_dir, "topics.txt"), "w", encoding="utf-8") as f:
                        f.write(topics)
            except Exception as e:
                topics = f"⚠️ Topic modeling failed: {e}"
                with open(os.path.join(output_dir, "topics.txt"), "w", encoding="utf-8") as f:
                    f.write(topics)

            # Step 7: Load all results safely
            def safe_read(file_name):
                path = os.path.join(output_dir, file_name)
                if os.path.exists(path):
                    with open(path, "r", encoding="utf-8") as f:
                        return f.read()
                return ""

            transcription = safe_read("transcription.txt")
            summary = safe_read("summary.txt")
            conclusion = safe_read("conclusion.txt")
            key_points = safe_read("key_points.txt").splitlines()
            entities = safe_read("entities.txt")
            keywords = safe_read("keywords.txt")

            # Final render
            return render_template('index.html',
                                   audio_url='/get_audio',
                                   transcription=transcription,
                                   summary=summary,
                                   conclusion=conclusion,
                                   key_points=key_points,
                                   entities=entities,
                                   keywords=keywords,
                                   topics=topics,
                                   detected_language=detected_language)

        except Exception as e:
            print("❌ EXCEPTION OCCURRED:", str(e))
            return render_template('index.html', error=f"❌ Error occurred: {str(e)}")

    return render_template('index.html', error="⚠️ Please enter a valid YouTube URL.")

@app.route('/get_audio')
def get_audio():
    audio_path = os.path.join(output_dir, "podcast_audio.mp3")
    return send_file(audio_path, as_attachment=False)

# ✅ Use public IP + port
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
