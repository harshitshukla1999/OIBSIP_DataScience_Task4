#  Spam Message Classification using Machine Learning

##  Project Overview

This project builds a **Spam Message Classifier** that can automatically
detect whether an SMS message is **Spam or Not Spam (Ham)** using
machine learning.

The system uses **Natural Language Processing (NLP)** techniques along
with a **Multinomial Naive Bayes classifier** to analyze message text
and classify it.

The model converts text into numerical features using **TF‑IDF
Vectorization** and then predicts whether a message is spam.

------------------------------------------------------------------------

#  Objectives

-   Detect spam SMS messages automatically
-   Apply text preprocessing techniques
-   Convert text data into numerical vectors using **TF‑IDF**
-   Train a **Naive Bayes machine learning model**
-   Evaluate model performance using multiple metrics
-   Predict new unseen messages

------------------------------------------------------------------------

# Dataset Information

Dataset used: **SMS Spam Collection Dataset**

Main columns used in the dataset:

  Column   Description
  -------- ---------------------
  v1       Label (ham or spam)
  v2       SMS message content

After preprocessing:

  Column          Description
  --------------- ---------------------------------------
  target          Binary label (0 = Not Spam, 1 = Spam)
  sms             Original message
  processed_sms   Cleaned message used for training

Dataset file required:

    spam.csv

Place the dataset in the same folder as the Python script.

------------------------------------------------------------------------

#  Technologies Used

-   **Python**
-   **Pandas** -- Data manipulation
-   **NumPy** -- Numerical operations
-   **Scikit‑learn** -- Machine learning
-   **TF‑IDF Vectorizer** -- Text feature extraction
-   **Multinomial Naive Bayes** -- Classification algorithm
-   **Matplotlib & Seaborn** -- Data visualization

------------------------------------------------------------------------

#  Project Workflow

##  Data Loading

The dataset is loaded using **Pandas** and unnecessary columns are
removed.

## Data Preprocessing

Text preprocessing includes:

-   Converting text to lowercase
-   Removing numbers and special characters
-   Keeping only alphabetical characters

This improves model performance by reducing noise.

------------------------------------------------------------------------

#  Machine Learning Pipeline

The project uses a **Scikit‑learn Pipeline** that combines:

1.  **TF‑IDF Vectorizer**
2.  **Multinomial Naive Bayes Classifier**

Pipeline structure:

    TF-IDF Vectorization → Naive Bayes Classifier

------------------------------------------------------------------------

# Model Evaluation

The model is evaluated using:

-   **Cross‑Validation**
-   **Accuracy Score**
-   **Classification Report**
-   **Confusion Matrix**

These metrics help understand how well the model performs in detecting
spam messages.

------------------------------------------------------------------------

# Visualization

A **Confusion Matrix Heatmap** is generated to visualize:

-   True Positives
-   True Negatives
-   False Positives
-   False Negatives

This helps analyze model performance visually.

------------------------------------------------------------------------

#  Important Feature Extraction

The program identifies **words strongly associated with spam messages**
using TF‑IDF scores.

Examples may include words like:

-   free
-   win
-   cash
-   prize
-   call

These keywords are commonly found in spam messages.

------------------------------------------------------------------------

# Predicting New Messages

The program includes a function that allows classification of new SMS
messages.

Example:

Message:

    Win cash prize now!!! Call immediately

Output:

    Spam | Confidence: 98%

------------------------------------------------------------------------

# How to Run the Project

##  Install Required Libraries

    pip install pandas numpy matplotlib seaborn scikit-learn

##  Place Dataset

Put the dataset file in the project folder:

    spam.csv

##  Run the Program

    python spam_classifier.py

------------------------------------------------------------------------

#  Project Structure

    OIBSIP_DataScience_Task4
    │
    ├── spam.csv
    ├── spam_classifier.py
    └── README.md

------------------------------------------------------------------------

# Expected Output

The program will:

-   Train the machine learning model
-   Show cross‑validation accuracy
-   Display classification metrics
-   Plot a confusion matrix heatmap
-   Predict a sample SMS message

------------------------------------------------------------------------

#  Future Improvements

Possible improvements:

-   Use **Deep Learning models (LSTM / BERT)**
-   Build a **web interface using Streamlit**
-   Deploy the model as an **API**
-   Create a **real‑time spam detection system**

------------------------------------------------------------------------

#  Author

Harshit Shukla
