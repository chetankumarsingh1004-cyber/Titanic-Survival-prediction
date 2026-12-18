#titanic_env(3.12.10)
import os
import pickle
import pandas as pd
from flask import Flask, render_template, request
import joblib

# Must be imported BEFORE pickle.load() so the pickle can resolve
# the FeatureEngineering class it was saved with.
from feature_engineering import FeatureEngineering  # noqa: F401

# ---------------------------------------------------------
# Use os module to build absolute, reliable paths
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_PATH = os.path.join(BASE_DIR, "pipeline.pkl")

app = Flask(__name__)

# ---------------------------------------------------------
# Load the trained pipeline once, at startup
# ---------------------------------------------------------
if not os.path.exists(PIPELINE_PATH):
    raise FileNotFoundError(
        f"Pipeline file not found at {PIPELINE_PATH}. "
        f"Make sure 'pipeline.pkl' is in the same folder as main.py."
    )

pipeline = joblib.load(PIPELINE_PATH)


def preprocess_input(form):
    """
    Build a DataFrame of RAW values matching the columns the pipeline's
    FeatureEngineering step expects: Name, Ticket, Cabin, Pclass, Sex,
    Age, SibSp, Parch, Fare, Embarked.

    The web form doesn't ask for a full name, ticket string, or cabin
    directly (too much to type) — instead it asks for the pieces that
    actually matter, and this function reconstructs strings in the
    shape FeatureEngineering expects to extract from.
    """
    # The form has no "title" field, so default it (won't raise KeyError)
    title = form.get("title", "Mr")
    name = f"Passenger, {title}. Unknown"        # matches r",\s*([^.]*)\."

    # The form has no "ticket_number" field either, so default it too
    ticket_number = form.get("ticket_number", "").strip()
    ticket = ticket_number if ticket_number else "0"

    # The form has no "cabin" field, so default it too
    cabin_letter = form.get("cabin", "").strip()
    cabin = cabin_letter if cabin_letter else None

    data = {
        "Pclass": [int(form["pclass"])],
        "Name": [name],
        "Sex": [form["sex"]],                    # raw string: "male" / "female"
        "Age": [float(form["age"])],
        "SibSp": [int(form["sibsp"])],
        "Parch": [int(form["parch"])],
        "Ticket": [ticket],
        "Fare": [float(form["fare"])],
        "Cabin": [cabin],
        "Embarked": [form["embarked"]],          # raw string: "S" / "C" / "Q"
    }
    return pd.DataFrame(data)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    error = None

    if request.method == "POST":
        try:
            input_df = preprocess_input(request.form)
            pred = pipeline.predict(input_df)[0]
            prediction = "Survived" if pred == 1 else "Did not survive"

            if hasattr(pipeline, "predict_proba"):
                proba = pipeline.predict_proba(input_df)[0]
                probability = round(max(proba) * 100, 2)
        except Exception as e:
            error = f"Something went wrong: {e}"

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)