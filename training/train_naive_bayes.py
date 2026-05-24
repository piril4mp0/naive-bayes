import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

def clean_text(text: str) -> str:
    """
    Cleans text by removing specific bias words (É falso, Não, São Falsos, Falso), 
    punctuation, numbers, and converting to lowercase.
    """
    text = str(text).lower()
    
    # 1. Remove specific prefixes (long to short to avoid partial matches)
    text = re.sub(r'^não é verdade( que)?\s*', '', text)
    text = re.sub(r'^é falso( que)?\s*', '', text)
    text = re.sub(r'^são falsos( que)?\s*', '', text)
    text = re.sub(r'^falso:?\s*', '', text)
    text = re.sub(r'^não:?\s*', '', text)
    
    # 2. Remove specific noise words globally
    text = re.sub(r'\bnão\b', '', text)
    text = re.sub(r'\bé falso\b', '', text)
    text = re.sub(r'\bsão falsos\b', '', text)
    text = re.sub(r'\bfalso\b', '', text)
    
    # 3. Standard cleaning
    text = re.sub(r'[^\w\s]', '', text) # Remove punctuation
    text = re.sub(r'\d+', '', text) # Remove numbers
    return text.strip()

def train_model(csv_path: str) -> None:
    """
    Loads textual data, vectorizes it, and trains a Multinomial Naive Bayes classifier.
    """
    nltk.download('stopwords', quiet=True)
    pt_stopwords = stopwords.words('portuguese')
    df = pd.read_csv(csv_path)
    
    # Pré-processamento: limpa a coluna de textos aplicando a nossa função
    df['news_title'] = df['news_title'].apply(clean_text)

    # 2. Isolate the features (X) and the target labels (y)
    X = df['news_title']
    y = df['isReal']
# 25% teste e 75% aplicação
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    vectorizer = CountVectorizer(stop_words=pt_stopwords)
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)
    
    # 5. Initialize and fit the Gaussian Naive Bayes classifier
    classifier = GaussianNB()
    classifier.fit(X_train_vectorized.toarray(), y_train)
    
    # 6. Evaluate the model's empirical performance
    predictions = classifier.predict(X_test_vectorized.toarray())
    print(f"Model Accuracy: {accuracy_score(y_test, predictions):.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, predictions))

if __name__ == "__main__":
    train_model("data/news.csv")
