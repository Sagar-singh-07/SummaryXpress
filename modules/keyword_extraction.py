from keybert import KeyBERT
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import nltk

# Download required NLTK data
nltk.download('punkt')
nltk.download('wordnet')

# Lemmatization function
def lemmatize_text(text):
    lemmatizer = WordNetLemmatizer()
    tokens = word_tokenize(text)
    lemmatized_text = ' '.join([lemmatizer.lemmatize(token) for token in tokens])
    return lemmatized_text

# Keyword extraction function
def extract_keywords(transcription, num_keywords=10):
    try:
        # You can specify the model for better control, default is fine for now
        model = KeyBERT()
        lemmatized_transcription = lemmatize_text(transcription)

        keywords = model.extract_keywords(
            lemmatized_transcription,
            keyphrase_ngram_range=(1, 2),
            top_n=num_keywords
        )

        keyword_list = [kw[0] for kw in keywords]  # extract only keywords from tuple
        print("\n✅ Extracted Keywords:\n", keyword_list)
        return ', '.join(keyword_list)

    except Exception as e:
        print(f"❌ Error in extracting keywords: {e}")
        return "Could not extract keywords due to error."
