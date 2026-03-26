import requests
import random
import time

url="http://127.0.0.1:5000/predict"

while True:

    data={
        "Temp":random.uniform(18,30),
        "Humidity":random.uniform(50,90),
        "CO2":random.uniform(350,600),
        "Days":random.randint(1,7)
    }

    r=requests.post(url,json=data)

    print("Sensor Data:",data)
    print("Prediction:",r.json())

    time.sleep(5)