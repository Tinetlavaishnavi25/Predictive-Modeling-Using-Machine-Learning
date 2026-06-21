import numpy as np
from flask import Flask, render_template, request, jsonify
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Load and train model
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
class_names = iris.target_names

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        features = data.get('features', [])
        if len(features) != 4:
            return jsonify({'error': 'Expected 4 features'}), 400
        
        pred = model.predict([features])[0]
        proba = model.predict_proba([features])[0]
        
        return jsonify({
            'prediction': class_names[pred],
            'confidence': float(max(proba))
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/status')
def status():
    return jsonify({'status': 'running', 'model': 'Logistic Regression'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
