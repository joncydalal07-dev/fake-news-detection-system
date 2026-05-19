import pandas as pd
import numpy as np
import re
import string
import joblib
import nltk

from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

nltk.download('stopwords')

fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")


fake["label"] = 0
true["label"] = 1


data = pd.concat([fake, true])


data = data.sample(frac=1, random_state=42)


data = data[["text", "label"]]


stop_words = set(stopwords.words('english'))


def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+", "", text)

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove extra spaces
    text = text.strip()

    # Split into words
    words = text.split()

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    # Join words again
    text = " ".join(words)

    return text

# ---------- APPLY CLEANING ----------

data["text"] = data["text"].apply(clean_text)

# ---------- FEATURES & LABELS ----------

X = data["text"]
y = data["label"]

# ---------- TF-IDF VECTORIZATION ----------

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(X)

# ---------- TRAIN TEST SPLIT ----------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ======================================================
# MODEL 1 : LOGISTIC REGRESSION
# ======================================================

print("\n==============================")
print("LOGISTIC REGRESSION")
print("==============================")

lr_model = LogisticRegression()

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_accuracy = accuracy_score(y_test, lr_pred)

print("\nAccuracy:", lr_accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, lr_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, lr_pred))

# ======================================================
# MODEL 2 : NAIVE BAYES
# ======================================================

print("\n==============================")
print("NAIVE BAYES")
print("==============================")

nb_model = MultinomialNB()

nb_model.fit(X_train, y_train)

nb_pred = nb_model.predict(X_test)

nb_accuracy = accuracy_score(y_test, nb_pred)

print("\nAccuracy:", nb_accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, nb_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, nb_pred))

# ======================================================
# MODEL 3 : RANDOM FOREST
# ======================================================

print("\n==============================")
print("RANDOM FOREST")
print("==============================")

rf_model = RandomForestClassifier(n_estimators=100)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nAccuracy:", rf_accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, rf_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, rf_pred))

# ======================================================
# BEST MODEL SELECTION
# ======================================================

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

print("Logistic Regression Accuracy :", lr_accuracy)
print("Naive Bayes Accuracy         :", nb_accuracy)
print("Random Forest Accuracy       :", rf_accuracy)

# ---------- SAVE BEST MODEL ----------

# Usually Logistic Regression works best

joblib.dump(lr_model, "fake_news_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\nBest model and vectorizer saved successfully!")

# ======================================================
# PREDICTION FUNCTION
# ======================================================

def predict_news(news_text):

    # Clean text
    cleaned_text = clean_text(news_text)

    # Convert text to vector
    text_vector = vectorizer.transform([cleaned_text])

    # Predict
    prediction = lr_model.predict(text_vector)[0]

    # Confidence Score
    probability = lr_model.predict_proba(text_vector)

    confidence = np.max(probability) * 100

    # Output
    if prediction == 0:
        result = "FAKE NEWS"
    else:
        result = "REAL NEWS"

    return result, confidence

# ======================================================
# TEST CUSTOM NEWS
# ======================================================

print("\n==============================")
print("CUSTOM NEWS TEST")
print("==============================")

sample_news = input("\nEnter news text:\n\n")

result, confidence = predict_news(sample_news)

print("\nPrediction :", result)
print("Confidence :", round(confidence, 2), "%")
