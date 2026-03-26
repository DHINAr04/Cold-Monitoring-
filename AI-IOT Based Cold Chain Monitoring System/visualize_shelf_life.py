import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# load regression model
model = joblib.load("shelf_life_model.pkl")

# temperature and humidity ranges
temp_range = np.linspace(10,30,20)
hum_range = np.linspace(40,90,20)

Temp, Hum = np.meshgrid(temp_range,hum_range)

co2_value = 400

days_pred = []

for t,h in zip(Temp.flatten(),Hum.flatten()):

    df = pd.DataFrame([{
        "Avg. Temp (C)":t,
        "Avg. Humidity (%)":h,
        "CO2 concentration(ppm)":co2_value
    }])

    days = model.predict(df)[0]

    days_pred.append(days)

days_pred = np.array(days_pred).reshape(Temp.shape)

# 3D surface plot
fig = plt.figure()

ax = fig.add_subplot(111,projection='3d')

ax.plot_surface(Temp,Hum,days_pred)

ax.set_xlabel("Temperature")
ax.set_ylabel("Humidity")
ax.set_zlabel("Days to Spoil")

plt.title("Shelf Life Prediction Surface")

plt.show()


# heatmap
plt.figure()

plt.contourf(Temp,Hum,days_pred,20)

plt.xlabel("Temperature")
plt.ylabel("Humidity")

plt.colorbar(label="Days to Spoil")

plt.title("Shelf Life Heatmap")

plt.show()