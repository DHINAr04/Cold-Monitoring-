import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier

data = pd.read_csv("datasets/Dataset.csv")

data["Spoiled"] = data["Spoiled"].map({"Yes":1,"No":0})

data["Temp_Humidity"] = data["Temp"] * data["Humidity"]
data["Gas_Ratio"] = data["CO2"] / data["Humidity"]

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

X_train,X_test,y_train,y_test = train_test_split(
X,y,test_size=0.2,random_state=42
)

model = CatBoostClassifier(
iterations=500,
depth=6,
learning_rate=0.1,
verbose=False
)

model.fit(X_train,y_train,cat_features=[0])

pred = model.predict(X_test)

print("Classification Accuracy:",accuracy_score(y_test,pred))

joblib.dump(model,"classification_model.pkl")

print("Classification model saved")