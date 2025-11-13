import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import nltk
from nltk.corpus import wordnet
from nltk.sentiment import SentimentIntensityAnalyzer
import string

# -------------------------------
# INITIAL SETUP
# -------------------------------
nltk.download("wordnet")
nltk.download("vader_lexicon")

st.set_page_config(page_title="Reverse Emotional Analysis Tool", layout="centered")

# -------------------------------
# DATA PREPARATION
# -------------------------------
st.title("Reverse Emotional Analysis Tool")
st.write("Analyze the emotional and opposite meaning of any word using AI sentiment analysis.")

df = pd.read_csv("data/reviews.csv").dropna()

sentiment_col = "sentiment" if "sentiment" in df.columns else df.columns[1]
review_col = "review" if "review" in df.columns else df.columns[0]

X_train, X_test, y_train, y_test = train_test_split(
    df[review_col], df[sentiment_col], test_size=0.2, random_state=42
)
vectorizer = CountVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)
acc = accuracy_score(y_test, model.predict(X_test_vec))

st.markdown(
    f"<div style='background-color:#f9f9f9; padding:12px; border-radius:10px; border:1px solid #ddd;'>"
    f"<b>Model trained successfully</b><br>Accuracy: <b style='color:#0073e6;'>{acc*100:.2f}%</b></div>",
    unsafe_allow_html=True,
)

# -------------------------------
# SENTIMENT CACHE
# -------------------------------
sia = SentimentIntensityAnalyzer()
all_words = " ".join(df[review_col]).split()
clean_words = [
    w.lower().strip(string.punctuation)
    for w in all_words
    if w.isalpha() and 2 < len(w) < 12
]
unique_words = sorted(list(set(clean_words)))
sentiment_cache = {w: sia.polarity_scores(w)["compound"] for w in unique_words}


def get_wordnet_antonyms(word):
    antonyms = []
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            if lemma.antonyms():
                antonyms.append(lemma.antonyms()[0].name())
    return list(set(antonyms))


def sentiment_score(word):
    return sentiment_cache.get(word, sia.polarity_scores(word)["compound"])


def get_sentiment_type(word):
    score = sentiment_score(word)
    if score > 0.05:
        return "positive"
    elif score < -0.05:
        return "negative"
    else:
        return "neutral"


# -------------------------------
# FRONTEND UI
# -------------------------------
st.markdown("---")
word = st.text_input("Enter a word to analyze:", placeholder="Type a word like happy, sad, calm, etc.")

if st.button("Analyze Word"):
    if not word.strip():
        st.warning("Please enter a valid word.")
    else:
        word = word.strip().lower()
        word_sentiment = get_sentiment_type(word)
        antonyms = get_wordnet_antonyms(word)
        if not antonyms:
            antonyms = ["No antonyms found"]

        opposite_sentiment = "negative" if word_sentiment == "positive" else "positive"
        scored = [(w, s) for w, s in sentiment_cache.items() if s != 0]
        if opposite_sentiment == "positive":
            top_words = sorted(scored, key=lambda x: x[1], reverse=True)[:8]
        else:
            top_words = sorted(scored, key=lambda x: x[1])[:8]
        top_words_list = [w for w, s in top_words]

        examples = (
            df[df[sentiment_col] == opposite_sentiment]
            .sample(3, random_state=42)[review_col]
            .tolist()
        )

        # -------------------------------
        # RESULT DISPLAY
        # -------------------------------
        st.markdown("---")
        st.subheader("Analysis Result")
        st.markdown(
            f"<div style='background-color:#ffffff; border-left:5px solid #0073e6; padding:12px; border-radius:8px;'>"
            f"<b>Word:</b> {word}<br>"
            f"<b>Detected Sentiment:</b> <span style='color:#0073e6;'>{word_sentiment}</span><br>"
            f"<b>True Antonyms:</b> {', '.join(antonyms)}<br>"
            f"<b>Top Opposite {opposite_sentiment} Words:</b> {', '.join(top_words_list)}</div>",
            unsafe_allow_html=True,
        )

        st.markdown("### Example Opposite Sentiment Sentences")
        for e in examples:
            e_clean = " ".join(e.split())[:300]
            st.markdown(
                f"<div style='background-color:#f8f8f8; padding:10px; border-radius:6px; margin-bottom:10px; border:1px solid #ddd;'>{e_clean}</div>",
                unsafe_allow_html=True,
            )
