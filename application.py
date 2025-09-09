from flask import Flask, render_template, request
import joblib
import pandas as pd  # <-- Add this

app = Flask(__name__)

model = joblib.load("src/artifacts/models/model.pkl")

# Define the same feature names you used during training
feature_names = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        sepal_length = float(request.form["SepalLengthCm"])
        sepal_width = float(request.form["SepalWidthCm"])
        petal_length = float(request.form["PetalLengthCm"])
        petal_width = float(request.form["PetalWidthCm"])

        input_data = pd.DataFrame(
            [[sepal_length, sepal_width, petal_length, petal_width]],
            columns=feature_names
        )

        prediction = model.predict(input_data)[0]

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)
