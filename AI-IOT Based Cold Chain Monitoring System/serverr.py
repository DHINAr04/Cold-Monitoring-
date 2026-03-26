from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# load models
classification_model = joblib.load("classification_model.pkl")
regression_model = joblib.load("shelf_life_model.pkl")


# ----------------------------
# feature creation
# ----------------------------
def make_features(fruit,temp,humidity,co2,days):

    temp_humidity = temp * humidity
    gas_ratio = co2 / humidity

    df = pd.DataFrame([{
        "Fruit":fruit,
        "Temp":temp,
        "Humidity":humidity,
        "CO2":co2,
        "Days":days,
        "Temp_Humidity":temp_humidity,
        "Gas_Ratio":gas_ratio
    }])

    return df


# ----------------------------
# SAFE ZONE SEARCH
# ----------------------------
def find_safe_zone(fruit,temp,humidity,co2,days):

    best=None
    best_prob=1.0

    for dt in [-3,-2,-1,0,1]:
        for dh in [-6,-3,0,3]:
            for dc in [-40,-20,0]:

                t=temp+dt
                h=humidity+dh
                c=co2+dc

                if h<=10:
                    continue

                df=make_features(fruit,t,h,c,days)

                prob=classification_model.predict_proba(df)[0][1]

                if prob<best_prob:

                    best_prob=prob
                    best=(t,h,c)

                if prob<0.5:
                    return {
                        "Temp":round(t,1),
                        "Humidity":round(h,1),
                        "CO2":round(c,1)
                    }

    if best:

        return {
            "Temp":round(best[0],1),
            "Humidity":round(best[1],1),
            "CO2":round(best[2],1)
        }

    return None


# ----------------------------
# HOME
# ----------------------------
@app.route("/")
def home():
    return render_template("index.html")


# ----------------------------
# PREDICTION API
# ----------------------------
@app.route("/predict",methods=["POST"])
def predict():

    fruit=request.form["fruit"]
    temp=float(request.form["temp"])
    humidity=float(request.form["humidity"])
    co2=float(request.form["co2"])
    days=float(request.form["days"])

    df=make_features(fruit,temp,humidity,co2,days)

    status=classification_model.predict(df)[0]
    prob=classification_model.predict_proba(df)[0][1]

    shelf_life=None
    suggestion=None
    adjustment=None

    if status==0:

        # safe → predict shelf life
        reg_input=pd.DataFrame([{
            "Avg. Temp (C)":temp,
            "Avg. Humidity (%)":humidity,
            "CO2 concentration(ppm)":co2
        }])

        shelf_life=regression_model.predict(reg_input)[0]

        result=f"Safe ✓ (Confidence {(1-prob)*100:.1f}%)"

    else:

        # risk → safe zone recommendation
        suggestion=find_safe_zone(fruit,temp,humidity,co2,days)

        if suggestion:

            adjustment={
                "Temp":round(suggestion["Temp"]-temp,1),
                "Humidity":round(suggestion["Humidity"]-humidity,1),
                "CO2":round(suggestion["CO2"]-co2,1)
            }

        result=f"Spoilage Risk ⚠ ({prob*100:.1f}%)"

    return jsonify({
        "result":result,
        "shelf_life":shelf_life,
        "suggestion":suggestion,
        "adjustment":adjustment
    })


if __name__=="__main__":
    app.run(debug=True)