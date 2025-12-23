# train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

def load_data(path: str = "spam.csv"):
    df = pd.read_csv(path, encoding="latin-1")
    # Adjust these if your file uses different column names
    if 'label' not in df.columns or 'text' not in df.columns:
        # Common Kaggle naming: v1 = label, v2 = text
        df = df.rename(columns={"v1": "label", "v2": "text"})
    df = df.dropna(subset=['text', 'label'])
    return df

def train_model(df: pd.DataFrame):
    X = df['text']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ('tfidf', TfidfVectorizer(
            lowercase=True,
            stop_words='english'
        )),
        ('clf', MultinomialNB())
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label='spam')
    rec = recall_score(y_test, y_pred, pos_label='spam')
    f1 = f1_score(y_test, y_pred, pos_label='spam')

    print("=== Evaluation on test set ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")

    return model

def main():
    df = load_data("spam.csv")
    model = train_model(df)

    # Save the whole pipeline (TF-IDF + classifier)
    joblib.dump(model, "spam_model.joblib")
    print("Model saved to spam_model.joblib")

if __name__ == "__main__":
    main()
