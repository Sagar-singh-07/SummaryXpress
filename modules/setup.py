import nltk
import warnings

def setup_nltk_resources():
    # Download all necessary NLTK datasets
    nltk.download('stopwords')
    nltk.download('punkt')
    nltk.download('punkt_tab')   # 🔥 Fix for tokenizer crash
    nltk.download('wordnet')

def suppress_warnings():
    # Ignore warnings during execution
    warnings.filterwarnings("ignore")

# If you run this file directly (for testing/debugging)
if __name__ == "__main__":
    setup_nltk_resources()
    suppress_warnings()
