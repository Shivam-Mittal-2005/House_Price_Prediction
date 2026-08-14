import pandas as pd
from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load dataset
data = pd.read_csv("cleaned_house_prediction.csv")

# Load trained model
pipe = pickle.load(open("RidgeModel.pkl", "rb"))


@app.route("/")
def index():
    locations = sorted(data["location"].unique())
    return render_template("index.html", locations=locations)


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get values from form
        location = request.form.get("location")
        bhk = request.form.get("bhk")
        bath = request.form.get("bath")
        sqft = request.form.get("total_sqft")

        print("Received:")
        print("Location:", location)
        print("BHK:", bhk)
        print("Bath:", bath)
        print("Sqft:", sqft)

        # Convert numeric values
        bhk = float(bhk)
        bath = float(bath)
        sqft = float(sqft)

        # Create input DataFrame
        input_data = pd.DataFrame(
            [[location, sqft, bath, bhk]],
            columns=["location", "total_sqft", "bath", "bhk"]
        )

        # Make prediction
        prediction = pipe.predict(input_data)[0]

        print("Prediction:", prediction)

        return str(round(prediction, 2))

    except Exception as e:
        print("ERROR:", e)
        return "Error: " + str(e)


if __name__ == "__main__":
    app.run(debug=True, port=5001)