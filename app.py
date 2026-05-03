from flask import Flask, request, jsonify
import joblib
model = joblib.load("churn_model.pkl")
import pandas as pd
app= Flask(__name__)
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    new_data = pd.DataFrame({"Age": [data["Age"]], "Salary": [data["Salary"]], "Complaints": [data["Complaints"]]})
    prediction = model.predict(new_data)
    return jsonify({"prediction": int(prediction[0])})
if __name__=="__main__":
    app.run(debug=True)
    

