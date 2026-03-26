import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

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
# ENCODE FRUIT
# -----------------------------
encoder = LabelEncoder()
data["Fruit"] = encoder.fit_transform(data["Fruit"])


# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
data["Temp_Humidity"] = data["Temp"] * data["Humidity"]
data["Gas_Ratio"] = data["CO2"] / data["Humidity"]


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
# MODELS
# -----------------------------
models = {

"SVM": SVC(),

"Random Forest": RandomForestClassifier(
    n_estimators=300,
    random_state=42
),

"CatBoost": CatBoostClassifier(
    iterations=500,
    depth=6,
    learning_rate=0.1,
    verbose=False
)

}


# -----------------------------
# TRAIN MODELS
# -----------------------------
results = {}

for name, model in models.items():

    if name == "CatBoost":
        model.fit(X_train, y_train, cat_features=[0])
    else:
        model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)

    results[name] = acc

    print(name, "Accuracy:", acc)


# -----------------------------
# VISUALIZE RESULTS
# -----------------------------
plt.figure()

sns.barplot(
    x=list(results.keys()),
    y=list(results.values())
)

plt.ylabel("Accuracy")
plt.title("Model Comparison")

plt.ylim(0,1)

plt.show()


# -----------------------------
# SAVE BEST MODEL
# -----------------------------
best_model_name = max(results, key=results.get)

print("\nBest Model:", best_model_name)

best_model = models[best_model_name]

joblib.dump(best_model, "best_spoilage_model.pkl")

print("Best model saved successfully")