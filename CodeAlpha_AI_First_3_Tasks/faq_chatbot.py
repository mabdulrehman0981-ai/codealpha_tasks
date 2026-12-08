
import json
import re
from pathlib import Path

import nltk
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
FAQ_PATH = BASE_DIR / "data" / "faqs.json"

def load_faqs():
    with FAQ_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list) or not data:
        raise ValueError("data/faqs.json must contain a non-empty list of FAQs.")
    return data

class FAQChatbot:
    def __init__(self, faqs):
        self.faqs = faqs
        self.stemmer = PorterStemmer()
        self.vectorizer = TfidfVectorizer(
            tokenizer=self.preprocess,
            token_pattern=None,
            lowercase=False,
        )
        self.questions = [item["question"] for item in faqs]
        self.question_matrix = self.vectorizer.fit_transform(self.questions)

    def preprocess(self, text):
        # NLTK tokenizer + stemming; no external NLTK corpus download is required.
        tokens = nltk.tokenize.TreebankWordTokenizer().tokenize(text.lower())
        cleaned = []
        for token in tokens:
            token = re.sub(r"[^a-z0-9]", "", token)
            if token and len(token) > 1:
                cleaned.append(self.stemmer.stem(token))
        return cleaned

    def answer(self, question):
        if not question or not question.strip():
            return "Please enter a question.", 0.0
        query_vector = self.vectorizer.transform([question])
        scores = cosine_similarity(query_vector, self.question_matrix)[0]
        best_index = int(scores.argmax())
        return self.faqs[best_index]["answer"], float(scores[best_index])
