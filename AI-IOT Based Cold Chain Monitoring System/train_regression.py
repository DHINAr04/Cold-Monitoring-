import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from catboost import CatBoostRegressor

data = pd.read_csv("datasets/Fruits.csv")

print(data.columns)

X = data[[
"Avg. Temp (C)",
"Avg. Humidity (%)",
"CO2 concentration(ppm)"
]]

y = data["Days to spoil"]

X_train,X_test,y_train,y_test = train_test_split(
X,y,test_size=0.2,random_state=42
)

model = CatBoostRegressor(
iterations=500,
depth=6,
learning_rate=0.1,
verbose=False
)

model.fit(X_train,y_train)

pred = model.predict(X_test)

print("MAE:",mean_absolute_error(y_test,pred))

joblib.dump(model,"shelf_life_model.pkl")

print("Regression model saved")