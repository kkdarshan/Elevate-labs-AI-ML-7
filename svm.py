import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

cancer = datasets.load_breast_cancer()
X = cancer.data[:, :2]   
y = cancer.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

linear_svm = SVC(kernel="linear", C=1.0, random_state=42)
linear_svm.fit(X_train, y_train)

rbf_svm = SVC(kernel="rbf", C=1.0, gamma=0.5, random_state=42)
rbf_svm.fit(X_train, y_train)

def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    print(f"\n{name} Results:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))

evaluate_model(linear_svm, X_test, y_test, "Linear SVM")
evaluate_model(rbf_svm, X_test, y_test, "RBF SVM")

linear_cv = cross_val_score(linear_svm, X_train, y_train, cv=5).mean()
rbf_cv = cross_val_score(rbf_svm, X_train, y_train, cv=5).mean()
print("\nCross-validation Accuracy:")
print("Linear SVM:", linear_cv)
print("RBF SVM:", rbf_cv)

def plot_decision_boundary(model, X, y, title):
    h = .02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),np.arange(y_min, y_max, h))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', marker='o')
    plt.title(title)
    plt.show()

plot_decision_boundary(linear_svm, X_train, y_train, "Decision Boundary - Linear SVM")
plot_decision_boundary(rbf_svm, X_train, y_train, "Decision Boundary - RBF SVM")
