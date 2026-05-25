import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Read preprocessed data
#path = r"C:\Users\91912\OneDrive\Documents\Applied NLP\Assignment 1\HW1 attached files Jan 26, 2025 354 PM"
# Load the CSV files
train_data = pd.read_csv(rf"cleaned_train_data.csv")
test_data = pd.read_csv(rf"cleaned_test_data.csv")

# Handle NaN values in 'preprocessed_review'
train_data['preprocessed_review'] = train_data['preprocessed_review'].fillna("")
test_data['preprocessed_review'] = test_data['preprocessed_review'].fillna("")

# Feature extraction using TF-IDF
tfidf = TfidfVectorizer(max_features=5000)
X_train = tfidf.fit_transform(train_data['preprocessed_review']).toarray()
X_test = tfidf.transform(test_data['preprocessed_review']).toarray()

y_train = train_data['label']
y_test = test_data['label']

# Function to train and evaluate a model
def evaluate_model(model, model_name):
    model.fit(X_train, y_train)  # Train the model
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate metrics
    train_accuracy = accuracy_score(y_train, y_train_pred)
    train_precision = precision_score(y_train, y_train_pred)
    train_recall = recall_score(y_train, y_train_pred)
    train_f1 = f1_score(y_train, y_train_pred)

    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_precision = precision_score(y_test, y_test_pred)
    test_recall = recall_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred)

    # Print metrics in required format
    print(f"{model_name} Metrics:")
    print(train_accuracy)  # Training Accuracy
    print(train_precision)  # Training Precision
    print(train_recall)  # Training Recall
    print(train_f1)  # Training F1-Score
    print(test_accuracy)  # Testing Accuracy
    print(test_precision)  # Testing Precision
    print(test_recall)  # Testing Recall
    print(test_f1)  # Testing F1-Score

# Evaluate each model
print("Perceptron")
evaluate_model(Perceptron(), "Perceptron")

print("SVM")
evaluate_model(SVC(kernel='linear', max_iter=1000), "SVM")

print("Logistic Regression")
evaluate_model(LogisticRegression(max_iter=1000), "Logistic Regression")

print("Multinomial Naive Bayes")
evaluate_model(MultinomialNB(), "Multinomial Naive Bayes")
