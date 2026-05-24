import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB # Better for text than GaussianNB
from sklearn.model_selection import cross_val_score
import nltk
from nltk.corpus import stopwords
from training.train_naive_bayes import clean_text

def run_diagnostics(csv_path: str):
    print(f"--- Deep Diagnostics for {csv_path} ---")
    df = pd.read_csv(csv_path)
    df['news_title'] = df['news_title'].apply(clean_text)
    
    nltk.download('stopwords', quiet=True)
    pt_stopwords = stopwords.words('portuguese')
    
    # Use MultinomialNB which is more standard for text classification
    vectorizer = CountVectorizer(stop_words=pt_stopwords)
    X = vectorizer.fit_transform(df['news_title'])
    y = df['isReal']
    
    clf = MultinomialNB()
    
    # 1. Cross-Validation (K-Fold)
    # Check if the model is stable across different subsets of data
    scores = cross_val_score(clf, X, y, cv=5)
    print(f"\n1. Cross-Validation Accuracy (5-fold): {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    # 2. Feature Importance (Top Words)
    # This shows what the model actually learned
    clf.fit(X, y)
    feature_names = vectorizer.get_feature_names_out()
    
    # log_prob contains the log probability of each word given a class
    # class 0 = False, class 1 = True
    for i, label in enumerate(['Fake', 'Real']):
        top_indices = np.argsort(clf.feature_log_prob_[i])[-15:]
        top_words = [feature_names[idx] for idx in top_indices]
        print(f"\nTop 15 words for '{label}' news:")
        print(", ".join(top_words[::-1]))

    # 3. Manual Inference Tester
    print("\n3. Testing specific phrases (Inference):")
    test_phrases = [
        "Trump recebe Lula na casa branca",
        "Trump declara guerra ao Irã",
        "Trump desiste: EUA não vai conseguir pegar o Urânio",
        "Trump anuncia taxas"
    ]
    
    for phrase in test_phrases:
        cleaned = clean_text(phrase)
        vec = vectorizer.transform([cleaned])
        pred = clf.predict(vec)[0]
        prob = clf.predict_proba(vec)[0]
        result = "REAL" if pred else "FAKE"
        print(f"[{result}] (Prob Real: {prob[1]:.2f}) -> {phrase}")

if __name__ == "__main__":
    run_diagnostics("data/news.csv")
