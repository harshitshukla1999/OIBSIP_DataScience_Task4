"""
Spam Message Classification using Machine Learning

This program detects whether an SMS message is spam or not
using TF-IDF vectorization and Multinomial Naive Bayes.
"""

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# reading dataset
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "spam.csv")

df = pd.read_csv(csv_path, encoding="latin-1")

df = df[["v1","v2"]]
df.columns = ["target","sms"]


# converting labels into binary values
df["target"] = df["target"].map({"ham": 0, "spam": 1})


# simple preprocessing to normalize text
def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text

df["processed_sms"] = df["sms"].apply(preprocess)


# splitting dataset
X_train, X_test, y_train, y_test = train_test_split(
    df["processed_sms"],
    df["target"],
    test_size=0.25,
    random_state=7
)


# building pipeline (vectorizer + classifier together)
model_pipeline = Pipeline([
    ("vectorizer", TfidfVectorizer(stop_words="english", max_df=0.9)),
    ("classifier", MultinomialNB())
])


# training model
model_pipeline.fit(X_train, y_train)


# checking cross-validation performance
cv_result = cross_val_score(model_pipeline, X_train, y_train, cv=5)
print("\nCross-validation scores:", cv_result)
print("Mean CV accuracy:", np.mean(cv_result))


# prediction on test set
y_pred = model_pipeline.predict(X_test)
final_accuracy = accuracy_score(y_test, y_pred)

print("\nTest Accuracy:", final_accuracy)
print("\nReport:\n")
print(classification_report(y_test, y_pred))


# visualizing confusion matrix
cmatrix = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cmatrix, annot=True, fmt="d")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix Overview")
plt.show()


# extracting important spam-related words
tfidf_step = model_pipeline.named_steps["vectorizer"]
nb_step = model_pipeline.named_steps["classifier"]

features = tfidf_step.get_feature_names_out()
spam_scores = nb_step.feature_log_prob_[1]

top_indices = np.argsort(spam_scores)[-10:]
important_words = features[top_indices]

print("\nWords strongly linked with Spam:")
print(important_words)


# function for new message classification
def classify_message(text):
    cleaned_text = preprocess(text)
    prediction = model_pipeline.predict([cleaned_text])[0]
    probability = model_pipeline.predict_proba([cleaned_text])[0][1]

    if prediction == 1:
        return "Spam | Confidence: " + str(round(probability * 100, 2)) + "%"
    else:
        return "Not Spam | Confidence: " + str(round((1 - probability) * 100, 2)) + "%"


# demonstration example
example_msg = "Win cash prize now!!! Call immediately"
print("\nSample Message:", example_msg)
print("Output:", classify_message(example_msg))


print("\nExecution completed.")