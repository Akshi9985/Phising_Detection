import streamlit as st
import pickle
import re
import nltk

# Load saved model & vectorizer
model = pickle.load(open("phishing_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

# Text cleaning function
nltk.download('punkt')
nltk.download('wordnet')
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)

# Streamlit UI
st.title("📧 Phishing Email Detector")
st.write("Enter an email text and find out if it's **Phishing or Legit**")

email_text = st.text_area("✍️ Paste your email here:")

if st.button("🔍 Predict"):
    if email_text.strip() != "":
        cleaned = clean_text(email_text)
        vector = tfidf.transform([cleaned]).toarray()
        prediction = model.predict(vector)[0]

        if prediction == 1:   # assume 1 = phishing
            st.error("🚨 This email is **Phishing**!")
        else:
            st.success("✅ This email looks **Legit**.")
    else:
        st.warning("⚠️ Please enter some text.")
