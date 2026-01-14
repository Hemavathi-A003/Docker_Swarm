from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load model once when the server starts
model = joblib.load("model.pkl")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not data or "features" not in data:
        return jsonify({"error": "Send JSON with key 'features'"}), 400

    features = data["features"]

    # Validate features: Iris needs 4 numbers
    if not isinstance(features, list) or len(features) != 4:
        return jsonify({"error": "features must be a list of 4 numbers"}), 400

    try:
        prediction = model.predict([features])[0]
        return jsonify({"prediction": prediction})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
