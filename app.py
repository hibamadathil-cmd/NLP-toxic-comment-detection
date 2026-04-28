import streamlit as st
import pickle
import re
import string

# Load saved model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Text cleaning function (same as training)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# UI Design
st.set_page_config(page_title="Content Moderation System", page_icon="🛡️")

st.title("🛡️ Automated Content Moderation System")
st.markdown("### Detect whether text is **Safe** or **Inappropriate**")

# Input box
user_input = st.text_area("✍️ Enter text here:")

# Button
if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text")
    else:
        # Preprocess
        cleaned = clean_text(user_input)

        # Convert to TF-IDF
        vector = vectorizer.transform([cleaned])

        # Predict
        prediction = model.predict(vector)[0]
        probability = model.predict_proba(vector)[0]

        confidence = max(probability)

        # Output
        st.markdown("---")
        st.subheader("Result:")

        if prediction == 1:
            st.error(f"🚨 Inappropriate Content\n\nConfidence: {confidence:.2f}")
        else:
            st.success(f"✅ Safe Content\n\nConfidence: {confidence:.2f}")

# Footer
st.markdown("---")
st.caption("Built using NLP + Machine Learning (TF-IDF + Logistic Regression)")