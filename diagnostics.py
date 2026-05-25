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

    # ===== FAKE NEWS =====
    "Tomar chá de boldo cura COVID-19",
    "Florais eliminam o coronavírus em 24 horas",
    "Alho cru impede infecção por COVID-19",
    "Vacina da COVID altera o DNA humano",
    "Beber água quente mata o coronavírus",
    "Máscaras causam intoxicação por gás carbônico",
    "COVID-19 foi criada em laboratório para controle populacional",
    "Vitamina C cura todos os casos de coronavírus",
    "5G espalha COVID-19 pelas cidades",
    "Inalar vapor com limão elimina o vírus",
    "Tomar ivermectina evita qualquer infecção por COVID-19",
    "Jovens são totalmente imunes ao coronavírus",
    "Coronavirus desaparece no calor do verão",
    "Prender a respiração por 10 segundos detecta COVID-19",
    "Coca-Cola combate o coronavírus",

    # ===== NOTÍCIAS REAIS =====
    "10 pessoas morrem de COVID-19 em hospital de São Paulo",
    "OMS declara pandemia de COVID-19 em 2020",
    "Hospitais registram aumento de internações por coronavírus",
    "Vacinas contra COVID-19 começam testes clínicos",
    "Uso de máscaras é recomendado para reduzir transmissão",
    "Brasil registra novos casos de COVID-19 em 2020",
    "Pesquisadores estudam eficácia de vacinas contra coronavírus",
    "Pacientes com COVID-19 ocupam leitos de UTI",
    "Autoridades recomendam distanciamento social durante pandemia",
    "COVID-19 provoca impactos econômicos no mundo inteiro",
    "Casos de coronavírus aumentam em várias capitais brasileiras",
    "Cientistas analisam variantes do coronavírus",
    "Pandemia de COVID-19 afeta escolas e universidades",
    "Profissionais da saúde enfrentam sobrecarga durante pandemia",
    "Vacinação reduz casos graves de COVID-19",

    # ===== NEUTRAS / AMBÍGUAS =====
    "Coronavírus preocupa autoridades de saúde",
    "Pessoas buscam tratamentos alternativos para COVID-19",
    "Especialistas discutem medidas contra pandemia",
    "Novas pesquisas sobre coronavírus são divulgadas",
    "Redes sociais espalham informações sobre COVID-19"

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
