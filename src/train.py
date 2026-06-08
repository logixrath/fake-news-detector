# importing libraries
import pandas as pd
import re
import pickle

#importing from Scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

#text processing function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text


# load data
fake = pd.read_csv("../data/Fake.csv")
real = pd.read_csv("../data/True.csv")

fake["label"] = 0
real["label"] = 1

news = pd.concat([fake, real])

df = news[["text", "label"]]
#data cleaning
df.dropna(inplace=True)

df["text"] = df["text"].apply(clean_text)

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)

pred = model.predict(X_test_tfidf)

print("Accuracy:", accuracy_score(y_test, pred))

pickle.dump(model, open("../model/model.pkl", "wb"))
pickle.dump(vectorizer, open("../model/vectorizer.pkl", "wb"))