# ============================================================
# FLASK BACKEND
# ============================================================

from flask import Flask, render_template, request

import pandas as pd

import pickle

# ============================================================
# CREATE APP
# ============================================================

app = Flask(__name__)

# ============================================================
# LOAD MODEL
# ============================================================

model = pickle.load(

    open("car_price_model.pkl", "rb")
)

# ============================================================
# GOODWILL DICTIONARY
# ============================================================

brand_goodwill = {

    "toyota": 9,

    "honda": 8,

    "bmw": 10,

    "mercedes-benz": 10,

    "hyundai": 7,

    "maruti": 8,

    "ford": 7,

    "audi": 9,

    "kia": 8,

    "chevrolet": 6,

    "volkswagen": 7,

    "skoda": 7,

    "nissan": 7,

    "renault": 6
}

# ============================================================
# HOME PAGE
# ============================================================

@app.route('/')

def home():

    return render_template("index.html")

# ============================================================
# PREDICT ROUTE
# ============================================================

@app.route('/predict', methods=['POST'])

def predict():

    try:

        # ====================================================
        # GET FORM VALUES
        # ====================================================

        car_name = request.form['car_name']

        year = int(request.form['year'])

        present_price = float(
            request.form['present_price']
        )

        driven_kms = int(
            request.form['driven_kms']
        )

        fuel_type = request.form['fuel_type']

        selling_type = request.form['selling_type']

        transmission = request.form['transmission']

        owner = int(request.form['owner'])

        # ====================================================
        # FEATURE ENGINEERING
        # ====================================================

        current_year = 2026

        car_age = current_year - year

        brand = car_name.split()[0].lower()

        goodwill = brand_goodwill.get(
            brand,
            5
        )

        # ====================================================
        # CREATE INPUT DATAFRAME
        # ====================================================

        input_df = pd.DataFrame({

            "Car_Name": [car_name],

            "Present_Price": [present_price],

            "Driven_kms": [driven_kms],

            "Fuel_Type": [fuel_type],

            "Selling_type": [selling_type],

            "Transmission": [transmission],

            "Owner": [owner],

            "Car_Age": [car_age],

            "Brand": [brand],

            "Goodwill": [goodwill]
        })

        # ====================================================
        # PREDICTION
        # ====================================================

        prediction = model.predict(
            input_df
        )[0]

        prediction = round(prediction, 2)

        # ====================================================
        # RETURN RESULT
        # ====================================================

        return render_template(

            "index.html",

            prediction_text=f"Estimated Car Price : ₹ {prediction} Lakhs"
        )

    except Exception as e:

        return render_template(

            "index.html",

            prediction_text=f"Error : {str(e)}"
        )

# ============================================================
# RUN APP
# ============================================================

if __name__ == "__main__":

    app.run(debug=True)