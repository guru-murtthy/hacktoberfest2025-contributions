from sklearn import svm, datasets
from sklearn.model_selection import train_test_split
import numpy as np

# Load digits dataset
digits = datasets.load_digits()
X = digits.data
y = digits.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create SVM classifier
clf = svm.SVC(kernel='rbf', gamma='scale')
clf.fit(X_train, y_train)

# Accuracy
accuracy = clf.score(X_test, y_test)
print(f"SVM Accuracy: {accuracy * 100:.2f}%")

# Predict on new data
predictions = clf.predict(X_test[:10])
print(f"\nFirst 10 predictions: {predictions}")
print(f"Actual values: {y_test[:10]}")
