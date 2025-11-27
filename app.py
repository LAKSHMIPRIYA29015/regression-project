from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# --- Load the saved model & polynomial transformer ---
# Make sure these files are in the same folder as app.py
with open('student_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('poly.pkl', 'rb') as poly_file:
    poly = pickle.load(poly_file)

# --- Home route ---
@app.route('/')
def home():
    return render_template('index.html')

# --- Prediction route ---
@app.route('/predict', methods=['POST'])
def predict():
    try:
        hours = float(request.form['hours'])
        # Convert input into polynomial features (if your model used PolynomialFeatures)
        X_poly = poly.transform([[hours]])
        prediction = model.predict(X_poly)
        output = round(prediction[0], 2)
        return render_template('index.html', prediction_text=f'Predicted Score: {output}')
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

# --- Run Flask app ---
if __name__ == "__main__":
    app.run(debug=True)
