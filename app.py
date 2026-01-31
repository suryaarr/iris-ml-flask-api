from flask import Flask, request, jsonify
import pickle
import numpy as np

# Load trained model
with open('iris_model.pkl', 'rb') as f:
    model = pickle.load(f)

app = Flask(__name__)

@app.route('/')
def home():
    return "Iris Model API is running."

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    # Basic input validation
    if not data or 'features' not in data:
        return jsonify({'error': 'Invalid input. Expected JSON with key \"features\"'}), 400

    try:
        features = np.array(data['features']).reshape(1, -1)
        prediction = model.predict(features)
        return jsonify({'prediction': prediction[0]})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
