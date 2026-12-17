from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "fake_job_postings.csv"
MODEL_PATH = BASE_DIR / "model.joblib"

df = pd.read_csv(CSV_PATH)
df["fraudulent"] = pd.to_numeric(df["fraudulent"], errors="coerce")
df = df.dropna(subset=["fraudulent"]).copy()
df["fraudulent"] = df["fraudulent"].astype(int)

cols = ["title", "company_profile", "description", "requirements", "benefits"]
df["text"] = df[cols].fillna("").agg(" ".join, axis=1).str.strip()
df = df[df["text"] != ""].drop_duplicates(subset="text")

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["fraudulent"], test_size=0.2, stratify=df["fraudulent"], random_state=42
)

model = make_pipeline(
    TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_features=50000),
    LogisticRegression(class_weight="balanced", max_iter=1000),
)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, target_names=["genuine", "fake"]))

joblib.dump(model, MODEL_PATH)
print(f"Saved model to {MODEL_PATH}")