# ============================================================
# CAR PRICE PREDICTION MODEL TRAINING
# ============================================================

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder

from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# LOAD DATASET
# ============================================================

print("Loading Dataset...")

df = pd.read_csv("car data.csv")

print("Dataset Loaded Successfully")

# ============================================================
# REMOVE DUPLICATES
# ============================================================

df.drop_duplicates(inplace=True)

# ============================================================
# FEATURE ENGINEERING
# ============================================================

current_year = 2026

df["Car_Age"] = current_year - df["Year"]

df.drop("Year", axis=1, inplace=True)

# ============================================================
# EXTRACT BRAND
# ============================================================

df["Brand"] = df["Car_Name"].apply(
    lambda x: x.split()[0].lower()
)

# ============================================================
# GOODWILL FEATURE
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

df["Goodwill"] = df["Brand"].map(
    brand_goodwill
)

df["Goodwill"] = df["Goodwill"].fillna(5)

# ============================================================
# FEATURES & TARGET
# ============================================================

X = df.drop("Selling_Price", axis=1)

y = df["Selling_Price"]

# ============================================================
# COLUMN TYPES
# ============================================================

categorical_columns = X.select_dtypes(
    include=["object"]
).columns

numerical_columns = X.select_dtypes(
    exclude=["object"]
).columns

# ============================================================
# PREPROCESSING
# ============================================================

numerical_pipeline = Pipeline(

    steps=[

        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)

categorical_pipeline = Pipeline(

    steps=[

        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),

        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)

preprocessor = ColumnTransformer(

    transformers=[

        (
            "num",
            numerical_pipeline,
            numerical_columns
        ),

        (
            "cat",
            categorical_pipeline,
            categorical_columns
        )
    ]
)

# ============================================================
# MODEL PIPELINE
# ============================================================

model = Pipeline(

    steps=[

        (
            "preprocessor",
            preprocessor
        ),

        (
            "regressor",

            RandomForestRegressor(

                n_estimators=300,

                random_state=42,

                max_depth=15
            )
        )
    ]
)

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42
)

# ============================================================
# TRAIN MODEL
# ============================================================

print("Training Model...")

model.fit(X_train, y_train)

print("Training Completed")

# ============================================================
# PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)

# ============================================================
# EVALUATION
# ============================================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("=" * 40)

print(f"MAE  : {mae:.2f}")

print(f"MSE  : {mse:.2f}")

print(f"RMSE : {rmse:.2f}")

print(f"R2 SCORE : {r2:.2f}")

# ============================================================
# SAVE MODEL
# ============================================================

pickle.dump(

    model,

    open("car_price_model.pkl", "wb")
)

print("\nModel Saved Successfully")

# ============================================================
# SAVE MODEL COLUMNS
# ============================================================

pickle.dump(

    X.columns.tolist(),

    open("model_columns.pkl", "wb")
)

print("Model Columns Saved")

# ============================================================
# SAMPLE TEST
# ============================================================

loaded_model = pickle.load(

    open("car_price_model.pkl", "rb")
)

sample_data = pd.DataFrame({

    "Car_Name": ["Toyota Innova"],

    "Present_Price": [18.5],

    "Driven_kms": [45000],

    "Fuel_Type": ["Diesel"],

    "Selling_type": ["Dealer"],

    "Transmission": ["Manual"],

    "Owner": [0],

    "Car_Age": [3],

    "Brand": ["toyota"],

    "Goodwill": [9]
})

prediction = loaded_model.predict(sample_data)

print("\nSample Prediction")

print(f"Predicted Price: ₹ {prediction[0]:.2f} Lakhs")