#!/home/swastik/Downloads/SaSCa2/.venv/bin/python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

df = pd.read_parquet("gold_imdb.parquet").sample(10000, random_state=42)

print("Dataset Count:", len(df))

X = df["clean_review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training Data:", len(X_train))
print("Testing Data :", len(X_test))

vectorizer = TfidfVectorizer(max_features=1000, stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Training Model...")
model = LogisticRegression(max_iter=100)
model.fit(X_train_vec, y_train)
print("Model Training Complete!")

predictions = model.predict(X_test_vec)

print("===== SAMPLE PREDICTIONS =====")
for review, actual, pred in zip(X_test[:5], y_test[:5], predictions[:5]):
    print(f"Review: {review[:60]}...")
    print(f"  Actual: {actual}  |  Predicted: {pred}\n")

accuracy = accuracy_score(y_test, predictions)
print("=================================")
print(f"Model Accuracy: {accuracy:.4f}")
print("=================================")

with open("imdb_sentiment_model.pkl", "wb") as f:
    pickle.dump({"model": model, "vectorizer": vectorizer}, f)

print("Model Saved Successfully!")