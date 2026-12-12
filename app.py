from pathlib import Path
import joblib
import pandas as pd
import re
import streamlit as st

ROOT = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    model = joblib.load(ROOT / "sentiment_model.joblib")
    vectorizer = joblib.load(ROOT / "sentiment_vectorizer.joblib")
    return model, vectorizer

def clean_text(text):
    text = re.sub(r"[^\w\s]", " ", str(text).lower())
    text = re.sub(r"\d+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

st.set_page_config(page_title="ChatGPT Yorum Duygusu", page_icon="💬")
st.title("ChatGPT Yorum Duygu Analizi")
st.write("Kaydedilmiş TF-IDF ve lojistik regresyon modeli bir yorumun duygu sınıfını tahmin eder.")
model, vectorizer = load_artifacts()

df = pd.read_csv(ROOT / "chatgpt_reviews.csv").dropna(subset=["Review", "Ratings"])
df["Duygu"] = df["Ratings"].apply(lambda rating: "Olumsuz" if rating <= 2 else "Notr" if rating == 3 else "Olumlu")
a, b = st.columns(2)
a.metric("Yorum sayisi", f"{len(df):,}")
b.metric("Model sinif sayisi", len(model.classes_))
st.bar_chart(df["Duygu"].value_counts())

yorum = st.text_area("Ingilizce yorumu gir", "This app is helpful and easy to use", height=120)
if st.button("Duyguyu tahmin et", type="primary") and yorum.strip():
    x = vectorizer.transform([clean_text(yorum)])
    probabilities = model.predict_proba(x)[0]
    prediction = model.classes_[probabilities.argmax()]
    st.subheader(f"Tahmin edilen duygu: {prediction}")
    st.dataframe(pd.DataFrame({"Duygu": model.classes_, "Olasilik": probabilities}).sort_values("Olasilik", ascending=False), hide_index=True)
st.caption("Duygu etiketleri puanlardan turetilmistir: 1-2 olumsuz, 3 notr, 4-5 olumlu.")
