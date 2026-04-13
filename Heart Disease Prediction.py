# -*- coding: utf-8 -*-
"""
Spyder Editor
HEART DISEASE PREDICTION - UCI Dataset

"""

import pandas as pd
print ("print version:", pd.__version__)

import numpy as np
print ("Numpy version:", np.__version__)

import scipy as sp
print("Scipy version:", sp.__version__)

from sklearn.model_selection import train_test_split
print("Scikit-model_selection :", train_test_split)

from sklearn.preprocessing import StandardScaler 
print("skelearn.preprocessing:", StandardScaler)

import matplotlib.pyplot as plt
print("Matplotlib:", plt)

import seaborn as sns
print("seaborn version:", sns.__version__)

from sklearn.linear_model import LogisticRegression
print("Scikit-linear-model:", LogisticRegression)

from sklearn.neighbors import KNeighborsClassifier
print("Scikit-neighbors:", KNeighborsClassifier)

from sklearn.svm import SVC
print("Scikit-svm:", SVC)

from sklearn.tree import DecisionTreeClassifier
print("Scikit-tree:", DecisionTreeClassifier)

from sklearn.ensemble import RandomForestClassifier
print("Scikit-ensemble:",  RandomForestClassifier)

from sklearn.metrics import accuracy_score
print("Scikit-metrics:", accuracy_score)

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
print("Scikit-metrics:", confusion_matrix, ConfusionMatrixDisplay)

from sklearn.metrics import classification_report
print("Scikit-metrics:", classification_report)

from sklearn.metrics import roc_curve, roc_auc_score
print("Scikit-metrics:", roc_curve, roc_auc_score)
from sklearn.svm import SVC
print("Scikit-metrics:", SVC)

from sklearn.model_selection import cross_val_score
print("Scikit-metrics:", cross_val_score)

# %% Cell 1
df = pd.read_csv(r'C:\Data Analysis\heart.csv')
print(df.head())

print (df.shape)
print(df.head(10))
print(df.info())
print(df.describe())
print(df["target"].value_counts())

# %% EDA Quick Visualization
# Target count
df["target"].value_counts().plot(kind="bar", color=["steelblue","tomato"])
plt.title("Heart Disease Distribution")
plt.xticks([0,1], ["No Disease","Disease"], rotation=0)
plt.show()

# Correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Age vs Max Heart Rate
sns.scatterplot(data=df, x="age", y="thalach", hue="target", palette=["blue","red"])
plt.title("Age vs Max Heart Rate")
plt.show()

# %% Preprocessing

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print("Train:", X_train.shape, "| Test:", X_test.shape)

# %% Train All 5 Models

models = {
    "Logistic Regression" : LogisticRegression(),
    "KNN"                 : KNeighborsClassifier(n_neighbors=5),
    "SVM"                 : SVC(),
    "Decision Tree"       : DecisionTreeClassifier(),
    "Random Forest"       : RandomForestClassifier(n_estimators=100)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{name:25s} → Accuracy: {acc:.2%}")


# %% Find Best K for KNN

train_acc = []
test_acc  = []

for k in range(1, 26):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    train_acc.append(accuracy_score(y_train, knn.predict(X_train)))
    test_acc.append(accuracy_score(y_test,  knn.predict(X_test)))

plt.plot(range(1,26), train_acc, label="Train", marker="o")
plt.plot(range(1,26), test_acc,  label="Test",  marker="s")
plt.title("KNN: K Value vs Accuracy")
plt.xlabel("K")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

best_k = test_acc.index(max(test_acc)) + 1
print(f"Best K = {best_k}  →  {max(test_acc):.2%}")  # K=12 → 86.89%

# %% Confusion Matrix

knn = KNeighborsClassifier(n_neighbors=12)
knn.fit(X_train, y_train)

cm = confusion_matrix(y_test, knn.predict(X_test))
ConfusionMatrixDisplay(cm, display_labels=["No Disease","Disease"]).plot(cmap="Blues")
plt.title("KNN Confusion Matrix (K=12)")
plt.show()

# %%Classification Report

print(classification_report(y_test, knn.predict(X_test),
      target_names=["No Disease", "Disease"]))

#%% Feature Importance (Random Forest)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

feat_imp = pd.Series(rf.feature_importances_, index=df.drop("target",axis=1).columns)
feat_imp.sort_values().plot(kind="barh", color="steelblue")
plt.title("Feature Importance — Random Forest")
plt.xlabel("Importance Score")
plt.show()

#%%  ROC Curve Comparison

models_prob = {
    "KNN (K=12)"    : KNeighborsClassifier(n_neighbors=12),
    "SVM"           : SVC(probability=True),
    "Random Forest" : RandomForestClassifier(n_estimators=100)
}

for name, model in models_prob.items():
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

plt.plot([0,1],[0,1],"k--")
plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

#%% Cross-Validation 
knn = KNeighborsClassifier(n_neighbors=12)
scores = cross_val_score(knn, X_train, y_train, cv=5, scoring="accuracy")

print(f"CV Scores : {scores.round(2)}")
print(f"Mean      : {scores.mean():.2%}")
print(f"Std Dev   : {scores.std():.2%}")

