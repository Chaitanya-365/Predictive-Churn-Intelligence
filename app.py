from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import joblib
import os

app = Flask(__name__)
app.secret_key = "supersecretkey"

# Load model and feature names
model = joblib.load("model/churn_model.pkl")
feature_names = joblib.load("model/feature_names.pkl")

# ------------------ HOME PAGE ------------------
@app.route("/")
def home():
    return redirect(url_for("login"))

# ------------------ LOGIN ------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        if username == "admin" and password == "admin123":
            session["user"] = username
            return redirect(url_for("dashboard"))
        else:
            return render_template("login.html", error="Invalid username or password")
    return render_template("login.html")

# ------------------ DASHBOARD ------------------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html")

# ------------------ PREDICT ------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = {
            "gender_Male": int(request.form.get("gender")),
            "SeniorCitizen": int(request.form.get("senior")),
            "Partner_Yes": int(request.form.get("partner")),
            "Dependents_Yes": int(request.form.get("dependents")),
            "tenure": float(request.form.get("tenure")),
            "MonthlyCharges": float(request.form.get("monthly")),
            "TotalCharges": float(request.form.get("total")),
            "Contract_Two year": int(request.form.get("contract")),
            "PaperlessBilling_Yes": int(request.form.get("paperless")),
            "PaymentMethod_Electronic check": int(request.form.get("payment"))
        }

        # Create DataFrame
        df = pd.DataFrame([data])

        # Fill missing columns with 0
        for col in feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[feature_names]

        # Prediction
        pred = model.predict(df)[0]
        result = "Churn" if pred == 1 else "No Churn"
        return render_template("result.html", result=result)

    except Exception as e:
        return render_template("result.html", result=f"Error during prediction: {str(e)}")

# ------------------ LOGOUT ------------------
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(debug=True)
