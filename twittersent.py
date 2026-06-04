import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

import kagglehub

# Download latest version
df = pd.read_csv(r'C:\Holidays\minimlproj\training.1600000.processed.noemoticon.csv', encoding='latin-1', header=None)
df=df[[0,5]]
df.columns=["polarity", "text"]
print(df.head())

# Keep only positive and negative sentiments
df = df[df['polarity'].isin([0, 4])]
print(df.head())
# Map polarity to binary labels (0 for negative, 1 for positive)
df = df[df.polarity != 2]
df['polarity'] = df['polarity'].map({0: 0, 4: 1})
print(df['polarity'].value_counts())

def clean_text(text):
    return text.lower()

df['clean_text'] = df['text'].apply(clean_text)

print(df[['text', 'clean_text']].head())
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'],
    df['polarity'],
    test_size=0.2,
    random_state=42
)

print("Train size:", len(X_train))
print("Test size:", len(X_test))

#this code version is for tfidf vectorizer
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF shape (train):", X_train_tfidf.shape)
print("TF-IDF shape (test):", X_test_tfidf.shape)

#train BernoulliNB
nb_model = BernoulliNB()
nb_model.fit(X_train_tfidf, y_train)

bnb_pred = nb_model.predict(X_test_tfidf)
print("BernoulliNB Accuracy:", accuracy_score(y_test, bnb_pred))
print("BernoulliNB Classification Report:\n", classification_report(y_test, bnb_pred))

#train SVM
svm=SVC(kernel='linear', random_state=42)
svm.fit(X_train_tfidf, y_train)

svm_pred=svm.predict(X_test_tfidf)
print("SVM Accuracy:", accuracy_score(y_test, svm_pred))
print("SVM Classification Report:\n", classification_report(y_test, svm_pred))

#train Logistic Regression
lr=LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_tfidf, y_train)

lr_pred=lr.predict(X_test_tfidf)
print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))
print("Logistic Regression Classification Report:\n", classification_report(y_test, lr_pred))

sample_texts = [
    "I love this product! It's amazing.",
    "This is the worst experience I've ever had.",
    "Not bad, but could be better.",
    "Absolutely fantastic! Highly recommend it.",
    "Terrible service, will never come back."
]
sample_tfidf = vectorizer.transform(sample_texts)

print("Sample Texts Predictions:")
print("BernoulliNB:", nb_model.predict(sample_tfidf))
print("SVM:", svm.predict(sample_tfidf))
print("Logistic Regression:", lr.predict(sample_tfidf))