import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.sentiment import SentimentIntensityAnalyzer
import string

# Download NLTK data (first run only)
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger_eng")
nltk.download("vader_lexicon")

print("Preparing dataset")
df = pd.read_csv("data/reviews.csv")
df = df.dropna()

sentiment_col = "sentiment" if "sentiment" in df.columns else df.columns[1]
review_col = "review" if "review" in df.columns else df.columns[0]
print(f"Using columns: review='{review_col}', sentiment='{sentiment_col}'")

print("Training model")
X_train, X_test, y_train, y_test = train_test_split(
    df[review_col], df[sentiment_col], test_size=0.2, random_state=42
)
vectorizer = CountVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)
acc = accuracy_score(y_test, model.predict(X_test_vec))
print(f"Model trained successfully. Accuracy: {acc*100:.2f}%")

# Initialize sentiment analyzer
sia = SentimentIntensityAnalyzer()

# --- Cache sentiment scores once ---
print("Preprocessing and caching sentiment scores...")
all_words = " ".join(df[review_col]).split()
clean_words = [
    w.lower().strip(string.punctuation)
    for w in all_words
    if w.isalpha() and 2 < len(w) < 12
]

unique_words = sorted(list(set(clean_words)))
sentiment_cache = {w: sia.polarity_scores(w)["compound"] for w in unique_words}
print(f"Cached {len(sentiment_cache)} unique word sentiment scores ✅")

# --- Helper functions ---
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

# --- Interactive loop ---
print("\nReverse Emotional Analysis Tool (Optimized + Cached)\n")

while True:
    word = input("Enter a word (or type 'exit'): ").strip().lower()
    if word == "exit":
        break
    if not word:
        print("Please enter a valid word.\n")
        continue

    word_sentiment = get_sentiment_type(word)
    antonyms = get_wordnet_antonyms(word)
    if not antonyms:
        antonyms = ["(No dictionary antonyms found)"]

    opposite_sentiment = "negative" if word_sentiment == "positive" else "positive"

    # Retrieve opposite sentiment words directly from cache
    scored = [(w, s) for w, s in sentiment_cache.items() if s != 0]
    if opposite_sentiment == "positive":
        top_words = sorted(scored, key=lambda x: x[1], reverse=True)[:10]
    else:
        top_words = sorted(scored, key=lambda x: x[1])[:10]
    top_words_list = [w for w, s in top_words]

    print(f"\n{word} is a {word_sentiment} word.")
    print("True antonyms:", ", ".join(antonyms))
    print(f"Top opposite {opposite_sentiment} words:")
    print("\n".join(top_words_list))

    examples = (
        df[df[sentiment_col] == opposite_sentiment]
        .sample(3, random_state=42)[review_col]
        .tolist()
    )
    print("\nExample sentences from opposite sentiment reviews:")
    for e in examples:
        e_clean = " ".join(e.split())[:400]
        print(e_clean)
    print("\n" + "-" * 60 + "\n")
