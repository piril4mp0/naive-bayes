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
        "Hospital registra aumento de internações por COVID-19",
        "Pesquisadores estudam novas variantes do coronavírus",
        "Vacinação reduz casos graves de COVID-19",
        "Secretaria de saúde confirma novos casos da doença",
        "Pacientes com COVID-19 permanecem internados em UTI",
        "Autoridades reforçam campanha de vacinação contra COVID-19",
        "Cientistas analisam eficácia das vacinas disponíveis",
        "Município amplia atendimento para pacientes com sintomas respiratórios",
        "Profissionais da saúde seguem monitorando casos de coronavírus",
        "Estudo aponta redução da mortalidade entre vacinados",
        "Novos boletins mostram queda no número de internações",
        "COVID-19 continua sendo monitorada pelas autoridades sanitárias",
        "Pesquisa avalia efeitos da COVID longa em pacientes recuperados",
        "Escolas mantêm protocolos de higiene durante surtos respiratórios",
        "Especialistas recomendam vacinação para grupos de risco",
        "Hospital abre novos leitos para tratamento de pacientes",
        "Campanha de imunização alcança milhares de pessoas no estado",
        "Laboratório divulga resultados de estudo sobre coronavírus",
        "Equipes de vigilância acompanham avanço de variantes da doença",
        "Secretaria divulga boletim epidemiológico atualizado",

        # ===== NEUTRAS / AMBÍGUAS =====
        "Coronavírus preocupa autoridades de saúde",
        "População busca informações sobre vacinação e prevenção",
        "Especialistas discutem novas estratégias contra a COVID-19",
        "Pesquisa investiga possíveis tratamentos para coronavírus",
        "Autoridades acompanham situação epidemiológica da região",
        "Novos estudos sobre COVID-19 são publicados nesta semana",
        "Cientistas avaliam impactos da pandemia na saúde pública",
        "Redes sociais aumentam circulação de notícias sobre coronavírus",
        "Município realiza campanha de conscientização sobre COVID-19",
        "Pesquisadores acompanham evolução das variantes do vírus",
        "Governo anuncia novas medidas para enfrentamento da doença"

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
