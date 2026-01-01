from flask import Flask, render_template, request, send_file
import pandas as pd
import os

from model import predict_damage_label

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# -------------------------------------------------
# Home Page
# -------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    uploaded_file_name = None

    if request.method == "POST":

        # -------------------------------
        # CASE 1: Single-row form input
        # -------------------------------
        if "submit_single" in request.form:
            data = {
                "building_age": int(request.form["building_age"]),
                "floors": int(request.form["floors"]),
                "pga": float(request.form["pga"]),
                "material": request.form["material"],
                "soil_type": request.form["soil_type"],
                "seismic_zone": request.form["seismic_zone"]
            }

            df = pd.DataFrame([data])
            prediction = predict_damage_label(df)[0]

        # -------------------------------
        # CASE 2: Excel file upload
        # -------------------------------
        elif "submit_excel" in request.form:
            file = request.files["excel_file"]

            if file.filename.endswith(".xlsx") or file.filename.endswith(".csv"):
                filepath = os.path.join(UPLOAD_FOLDER, file.filename)
                file.save(filepath)

                if file.filename.endswith(".csv"):
                    df = pd.read_csv(filepath)
                else:
                    df = pd.read_excel(filepath)

                # Predict for all rows
                df["Predicted_Damage"] = predict_damage_label(df)

                output_path = os.path.join(
                    OUTPUT_FOLDER, f"predicted_{file.filename}"
                )

                if file.filename.endswith(".csv"):
                    df.to_csv(output_path, index=False)
                else:
                    df.to_excel(output_path, index=False)

                uploaded_file_name = output_path

    return render_template(
        "index.html",
        prediction=prediction,
        uploaded_file_name=uploaded_file_name
    )


# -------------------------------------------------
# Download Predicted Excel
# -------------------------------------------------
@app.route("/download")
def download():
    filename = request.args.get("file")
    return send_file(filename, as_attachment=True)


# -------------------------------------------------
# Run Flask App
# -------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)


@app.route("/download")
def download():
    return send_file("uploads/damage_predictions.xlsx", as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
