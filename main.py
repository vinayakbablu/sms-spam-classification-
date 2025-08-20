# sms_spam_app.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import streamlit as st

# 1. Load Dataset
df = pd.read_csv("spam_sms.csv")

# Assuming dataset has columns ['v1', 'v2'] → (label, message)
df['v1'] = df['v1'].map({'ham': 0, 'spam': 1})

# Split
X = df['v2']
y = df['v1']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train Model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Accuracy
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)

# Function for Prediction
def predict_message(msg):
    msg_tfidf = vectorizer.transform([msg])
    pred = model.predict(msg_tfidf)[0]
    return "Spam 🚨" if pred == 1 else "NOT SPAM ✅"

# Streamlit UI
st.set_page_config(page_title="SMS Spam Classifier", page_icon="📱")
st.title("📱 SMS Spam Classification App")
st.write("This app classifies SMS messages as **Spam 🚨** or **NOT SPAM  ✅**")

# Show dataset info
with st.expander("📊 Dataset Preview"):
    st.write(df.head())
    st.write(f"Dataset Size: {df.shape}")
    st.write(f"Model Accuracy: {acc*100:.2f}%")

# User input
user_input = st.text_area("✉️ Enter your SMS message here:")

if st.button("Classify"):
    if user_input.strip() != "":
        prediction = predict_message(user_input)
        st.subheader(f"Prediction: {prediction}")
    else:
        st.warning("Please enter a message to classify.")
