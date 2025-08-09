import os
import numpy as np
import pickle
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Load the saved models and preprocessing tools
with open("models_combined.pkl", "rb") as f:
    bundle = pickle.load(f)

reg_model = bundle['reg_model']
clf_model = bundle['clf_model']
scaler = bundle['scaler']
imputer = bundle['imputer']
columns = bundle['columns']
label_encoder = bundle['label_encoder']

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        user_input = data['features']

        # Filter only numeric features
        numeric_input = {}
        for col in columns:
            try:
                numeric_input[col] = float(user_input.get(col, 0))
            except:
                numeric_input[col] = 0  # fallback if conversion fails

        # Ensure correct order
        input_array = [numeric_input[col] for col in columns]
        input_array = np.array(input_array).reshape(1, -1)

        # Preprocess
        input_imputed = imputer.transform(input_array)
        input_scaled = scaler.transform(input_imputed)

        # Predictions
        capacity_pred = reg_model.predict(input_scaled)[0]
        fuel_class_idx = clf_model.predict(input_scaled)[0]
        fuel_pred = label_encoder.inverse_transform([fuel_class_idx])[0]

        return jsonify({
            'predicted_capacity_mw': round(capacity_pred, 2),
            'predicted_primary_fuel': fuel_pred
        })

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
