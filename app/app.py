from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Model directory
MODEL_DIR = os.path.join(BASE_DIR, "artifacts", "models")
FEATURE_DIR = os.path.join(BASE_DIR, "artifacts", "feature_selector")

# Load trained models
ridge_model = joblib.load(
    os.path.join(MODEL_DIR, "ridge_model.pkl")
)

knn_model = joblib.load(
    os.path.join(MODEL_DIR, "knn_model.pkl")
)

naive_bayes_model = joblib.load(
    os.path.join(MODEL_DIR, "naive_bayes_model.pkl")
)

isolation_forest_model = joblib.load(
    os.path.join(MODEL_DIR, "isolation_forest_model.pkl")
)

# Load selected features
selected_features = joblib.load(
    os.path.join(FEATURE_DIR, "selected_features.pkl")
)

print("All models loaded successfully!")
print("Selected features:", selected_features)


@app.route("/")
def home():
    return jsonify({
        "message": "Student Behaviour Anomaly Detection API is running!"
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        # Convert input data into DataFrame
        input_data = pd.DataFrame([data])

        # Keep only selected features in correct order
        input_data = input_data[selected_features]

        # Academic performance predictions
        ridge_prediction = ridge_model.predict(input_data)[0]
        knn_prediction = knn_model.predict(input_data)[0]

        # Naive Bayes anomaly prediction
        nb_prediction = naive_bayes_model.predict(input_data)[0]

        # Isolation Forest anomaly prediction
        iso_prediction = isolation_forest_model.predict(input_data)[0]

        # Convert Isolation Forest output
        iso_prediction = 1 if iso_prediction == -1 else 0

        return jsonify({
            "ridge_predicted_score": round(float(ridge_prediction), 2),
            "knn_predicted_score": round(float(knn_prediction), 2),

            "naive_bayes_anomaly": int(nb_prediction),
            "isolation_forest_anomaly": int(iso_prediction),

            "message": "Prediction completed successfully!"
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 400


if __name__ == "__main__":
    app.run(debug=True)