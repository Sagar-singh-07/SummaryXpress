from transformers import pipeline
from nltk.tokenize import word_tokenize, sent_tokenize

def summarize_text(transcription):
    if not transcription or not transcription.strip():
        return "", "", []

    if len(transcription.split()) < 50:
        return transcription.strip(), transcription.strip(), [transcription.strip()]

    try:
        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    except Exception as e:
        print(f"❌ Error loading summarizer model: {e}")
        return "⚠️ Summarizer model failed to load.", "", []

    target_length = 150
    max_chunk_chars = 800

    chunks = [transcription[i:i + max_chunk_chars] for i in range(0, len(transcription), max_chunk_chars)]
    summaries = []
    total_words = 0

    for chunk in chunks:
        input_length = len(word_tokenize(chunk))
        if input_length < 10:
            print(f"⚠️ Skipping short chunk (tokens={input_length})")
            continue

        words_left = max(target_length - total_words, 30)
        if words_left <= 0:
            break

        max_length = min(input_length * 2, words_left * 2)
        min_length = max(20, max_length // 2)
        if min_length >= max_length:
            max_length = min_length + 5

        try:
            summary_output = summarizer(chunk, max_length=max_length, min_length=min_length, do_sample=False)

            if not summary_output or not summary_output[0].get("summary_text", "").strip():
                print("⚠️ Empty summary returned for chunk")
                continue

            summary_text = summary_output[0]["summary_text"]

        except Exception as e:
            print(f"❌ Summarization error for chunk: {e}")
            continue

        sentences = sent_tokenize(summary_text)
        for sentence in sentences:
            sentence_words = word_tokenize(sentence)
            if total_words + len(sentence_words) > target_length:
                break
            summaries.append(sentence)
            total_words += len(sentence_words)

        if total_words >= target_length:
            break

    final_summary = " ".join(summaries)

    if len(summaries) >= 2:
        conclusion = " ".join(summaries[-2:])
    elif len(summaries) == 1:
        conclusion = summaries[0]
    else:
        conclusion = "⚠️ No conclusion available."

    key_points = [s for s in summaries if len(s.split()) > 5][:4]
    if not key_points and summaries:
        key_points = summaries[:2]
    elif not key_points:
        key_points = ["⚠️ Not enough summary content."]

    return final_summary.strip(), conclusion.strip(), key_points
