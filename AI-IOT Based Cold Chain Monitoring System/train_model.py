import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from catboost import CatBoostClassifier


# -----------------------------
# LOAD DATASET
# -----------------------------
data = pd.read_csv("datasets/Dataset.csv")

print("\nDataset Preview\n")
print(data.head())


# -----------------------------
# CLEAN DATA
# -----------------------------
data["Spoiled"] = data["Spoiled"].map({"Yes":1,"No":0})


# -----------------------------
# DATASET VISUALIZATION
# -----------------------------

# Spoiled vs Safe
plt.figure()
sns.countplot(x="Spoiled", data=data)
plt.title("Spoiled vs Safe Samples")
plt.show()


# Fruit distribution
plt.figure()
sns.countplot(x="Fruit", data=data)
plt.title("Fruit Distribution")
plt.xticks(rotation=45)
plt.show()


# Temperature distribution
plt.figure()
sns.histplot(data["Temp"], kde=True)
plt.title("Temperature Distribution")
plt.show()


# Humidity distribution
plt.figure()
sns.histplot(data["Humidity"], kde=True)
plt.title("Humidity Distribution")
plt.show()


# CO2 distribution
plt.figure()
sns.histplot(data["CO2"], kde=True)
plt.title("CO2 Distribution")
plt.show()


# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
data["Temp_Humidity"] = data["Temp"] * data["Humidity"]
data["Gas_Ratio"] = data["CO2"] / data["Humidity"]


# -----------------------------
# CORRELATION HEATMAP
# -----------------------------
plt.figure(figsize=(8,6))
sns.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()


# -----------------------------
# FEATURES
# -----------------------------
X = data[[
    "Fruit",
    "Temp",
    "Humidity",
    "CO2",
    "Days",
    "Temp_Humidity",
    "Gas_Ratio"
]]

y = data["Spoiled"]


# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# -----------------------------
# CATBOOST MODEL
# -----------------------------
model = CatBoostClassifier(
    iterations=500,
    depth=6,
    learning_rate=0.1,
    loss_function='Logloss',
    verbose=False
)

model.fit(X_train, y_train, cat_features=[0])


# -----------------------------
# PREDICTION
# -----------------------------
pred = model.predict(X_test)


# -----------------------------
# ACCURACY
# -----------------------------
accuracy = accuracy_score(y_test, pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report\n")
print(classification_report(y_test, pred))


# -----------------------------
# CONFUSION MATRIX
# -----------------------------
cm = confusion_matrix(y_test, pred)

plt.figure()
sns.heatmap(cm, annot=True, cmap="Blues",
            xticklabels=["Safe","Spoiled"],
            yticklabels=["Safe","Spoiled"])

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------
importance = model.get_feature_importance()

features = [
    "Fruit",
    "Temp",
    "Humidity",
    "CO2",
    "Days",
    "Temp_Humidity",
    "Gas_Ratio"
]

plt.figure()
sns.barplot(x=importance, y=features)

plt.title("Feature Importance")
plt.show()


# -----------------------------
# SAVE MODEL
# -----------------------------
joblib.dump(model,"catboost_model.pkl")

print("\nModel saved successfully")