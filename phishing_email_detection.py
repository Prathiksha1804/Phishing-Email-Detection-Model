import os

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
file_path = os.path.join(os.path.dirname(__file__), "phishing_email.csv")
data = pd.read_csv(file_path)

# Load dataset
data = pd.read_csv("phishing_email.csv")

# Features and labels
X = data["Email"]
y = data["Label"]

# Convert text into numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", round(accuracy * 100, 2), "%")

# Confusion Matrix
print("\nConfusion Matrix")
print(confusion_matrix(y_test, predictions))

# User Input
print("\n------ Email Detection ------")
email = input("Enter Email Text: ")

email_vector = vectorizer.transform([email])
result = model.predict(email_vector)

print("\nPrediction:", result[0])