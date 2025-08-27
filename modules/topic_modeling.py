from gensim import corpora
from gensim.models import LdaModel
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from gensim.parsing.preprocessing import STOPWORDS
import nltk
import re
import os

# 🔹 Clean and lemmatize each sentence
def preprocess_text(transcription):
    stop_words = set(stopwords.words('english')).union(STOPWORDS)
    tokens = word_tokenize(transcription.lower())
    tokens = [word for word in tokens if word.isalpha() and word not in stop_words and len(word) > 2]

    lemmatizer = nltk.WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return tokens

# 🔹 Split full transcript into sentence-wise token lists
def preprocess_and_split(transcription):
    sentences = re.split(r'(?<=[.!?])\s+', transcription)
    processed_sentences = [preprocess_text(sentence) for sentence in sentences]
    processed_sentences = [sentence for sentence in processed_sentences if sentence]

    # 🔍 Debug output
    print(f"📌 Total processed sentences: {len(processed_sentences)}")
    for i, s in enumerate(processed_sentences):
        print(f"→ Sentence {i+1}: {s}")

    return processed_sentences

# 🔹 Build LDA topic model
def build_lda_model(text_data, num_topics=5):
    if not text_data or all(len(tokens) == 0 for tokens in text_data):
        raise ValueError("❌ No valid content for topic modeling. Skipping LDA.")

    dictionary = corpora.Dictionary(text_data)
    dictionary.filter_extremes(no_below=2, no_above=0.5)

    if len(dictionary) == 0:
        raise ValueError("❌ Dictionary is empty after filtering. Cannot build topics.")

    corpus = [dictionary.doc2bow(text) for text in text_data]
    if all(len(c) == 0 for c in corpus):
        raise ValueError("❌ Corpus is empty. No words available to build LDA model.")

    lda_model = LdaModel(corpus, num_topics=num_topics, id2word=dictionary, passes=50,
                         alpha='auto', eta='auto', random_state=42)
    return lda_model

# 🔹 Print and save topics to file
def print_and_save_topics(lda_model, num_words=3, output_file="topics.txt", output_dir="data/output"):
    topics = lda_model.print_topics(num_words=num_words)
    print("\n✅ Extracted Topics:")

    output_path = os.path.join(output_dir, output_file)
    with open(output_path, 'w', encoding='utf-8') as file:
        for topic_id, topic in topics:
            topic_words = []
            for word in topic.split(' + '):
                try:
                    match = re.findall(r'"(.*?)"', word)
                    if match:
                        topic_words.append(match[0])
                    else:
                        print(f"⚠️ Skipping unmatched word: {word}")
                except Exception as e:
                    print(f"⚠️ Error extracting topic word: {e}")
            topic_str = f"Topic {topic_id}: {', '.join(topic_words)}\n"
            print(topic_str)
            file.write(topic_str)

    print(f"✅ Topics saved to {output_path}")

