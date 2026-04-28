import pandas as pd
import re
import string
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("📥 Loading dataset...")
df = pd.read_csv("train.csv")   # since it's in same folder

# Create label
df['label'] = df[['toxic','obscene','insult','threat','identity_hate']].max(axis=1)

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

df['clean_text'] = df['comment_text'].apply(clean_text)

# Reduce size (optional)
df = df.sample(30000, random_state=42)

print("🔠 Applying TF-IDF...")
tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df['clean_text'])
y = df['label']

print("✂️ Splitting...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

print("🤖 Training...")
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

print("📊 Evaluating...")
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

print("💾 Saving...")
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(tfidf, open("vectorizer.pkl", "wb"))

print("✅ Done!")