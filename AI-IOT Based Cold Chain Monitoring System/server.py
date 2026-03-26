from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("best_spoilage_model.pkl")


# -------------------------------
# CREATE DATAFRAME FOR PREDICTION
# -------------------------------
def make_df(fruit,temp,humidity,co2,days):

    temp_humidity = temp*humidity
    gas_ratio = co2/humidity

    return pd.DataFrame([{
        "Fruit":fruit,
        "Temp":temp,
        "Humidity":humidity,
        "CO2":co2,
        "Days":days,
        "Temp_Humidity":temp_humidity,
        "Gas_Ratio":gas_ratio
    }])


# --------------------------------
# FIND MAXIMUM SAFE ZONE (FAST)
# --------------------------------
def find_best_zone(fruit,temp,humidity,co2,days):

    best = None
    best_prob = 1.0

    step_temp = [-2,-1,0,1]
    step_hum = [-5,-2,0,2]
    step_co2 = [-30,-15,0]

    for _ in range(8):

        improved = False

        for dt in step_temp:
            for dh in step_hum:
                for dc in step_co2:

                    t = temp + dt
                    h = humidity + dh
                    c = co2 + dc

                    if h <= 10:
                        continue

                    df = make_df(fruit,t,h,c,days)

                    prob = model.predict_proba(df)[0][1]

                    if prob < best_prob:

                        best_prob = prob
                        best = (t,h,c)
                        improved = True

        if not improved:
            break

        temp,humidity,co2 = best

        if best_prob < 0.5:
            break

    if best:

        return {
            "Temp":round(best[0],1),
            "Humidity":round(best[1],1),
            "CO2":round(best[2],1),
            "risk":round(best_prob*100,2)
        }

    return None


# -------------------------------
# HOME PAGE
# -------------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -------------------------------
# PREDICTION API
# -------------------------------
@app.route("/predict",methods=["POST"])
def predict():

    fruit = request.form["fruit"]
    temp = float(request.form["temp"])
    humidity = float(request.form["humidity"])
    co2 = float(request.form["co2"])
    days = float(request.form["days"])

    df = make_df(fruit,temp,humidity,co2,days)

    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    suggestion = None
    adjustment = None

    if pred == 1:

        suggestion = find_best_zone(
            fruit,temp,humidity,co2,days
        )

        if suggestion:

            adjustment = {
                "Temp":round(suggestion["Temp"]-temp,1),
                "Humidity":round(suggestion["Humidity"]-humidity,1),
                "CO2":round(suggestion["CO2"]-co2,1)
            }

        result = f"Spoiled ⚠ (Risk {prob*100:.1f}%)"

    else:

        result = f"Safe ✓ (Confidence {(1-prob)*100:.1f}%)"

    return jsonify({
        "result":result,
        "suggestion":suggestion,
        "adjustment":adjustment
    })


if __name__ == "__main__":
    app.run(debug=True)