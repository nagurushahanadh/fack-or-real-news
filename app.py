from flask import Flask, request, jsonify
import joblib

# Load trained model and vectorizer
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data.get('text', '')
    if not text:
        return jsonify({"error": "No text provided"}), 400

    vect = vectorizer.transform([text])
    prediction = model.predict(vect)[0]
    
    return jsonify({
        "input": text,
        "prediction": prediction,
        "output": "Yes" if prediction == "REAL" else "No"
    })

if __name__ == "__main__":
    app.run(debug=True)
