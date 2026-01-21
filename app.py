from flask import Flask, render_template, request, jsonify
import pickle, json, random

app = Flask(__name__)

model = pickle.load(open("model/chatbot_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

with open("data/intents.json") as f:
    intents = json.load(f)

def get_bot_response(user_input):
    X = vectorizer.transform([user_input])
    tag = model.predict(X)[0]

    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_msg = request.json["message"]
    bot_msg = get_bot_response(user_msg)
    return jsonify({"response": bot_msg})

if __name__ == "__main__":
    app.run(debug=True)
