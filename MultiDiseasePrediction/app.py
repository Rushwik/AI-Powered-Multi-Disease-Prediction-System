
import os

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    send_file
)

import joblib
import pandas as pd
import mysql.connector

from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)


app = Flask(__name__)

# =========================================================
# SECURITY CONFIGURATION
# =========================================================

# Set these values as environment variables.
app.secret_key = os.environ.get("FLASK_SECRET_KEY")

if not app.secret_key:
    raise RuntimeError("FLASK_SECRET_KEY environment variable is not set.")


# =========================================================
# MYSQL CONFIGURATION
# =========================================================

db_config = {
    "host": os.environ.get("DB_HOST", "localhost"),
    "user": os.environ.get("DB_USER", "root"),
    "password": os.environ.get("DB_PASSWORD"),
    "database": os.environ.get("DB_NAME", "multidisease_db")
}

if not db_config["password"]:
    raise RuntimeError("DB_PASSWORD environment variable is not set.")


def get_db_connection():
    return mysql.connector.connect(**db_config)


# =========================================================
# LOAD MACHINE LEARNING MODELS
# =========================================================

diabetes_model = joblib.load("models/diabetes_model.pkl")
heart_model = joblib.load("models/heart_model.pkl")
ckd_model = joblib.load("models/ckd_model.pkl")


# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():
    return render_template("index.html")


# =========================================================
# REGISTER
# =========================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        full_name = request.form["full_name"].strip()
        email = request.form["email"].strip()
        password = request.form["password"]

        hashed_password = generate_password_hash(password)

        connection = None
        cursor = None

        try:
            connection = get_db_connection()
            cursor = connection.cursor()

            query = """
                INSERT INTO users
                (full_name, email, password)
                VALUES (%s, %s, %s)
            """

            cursor.execute(
                query,
                (full_name, email, hashed_password)
            )

            connection.commit()

            return redirect(url_for("login"))

        except mysql.connector.IntegrityError:
            return "Email already registered.", 400

        except Exception:
            app.logger.exception("Registration failed")
            return "Registration failed. Please try again.", 500

        finally:
            if cursor:
                cursor.close()

            if connection:
                connection.close()

    return render_template("register.html")


# =========================================================
# LOGIN
# =========================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form["email"].strip()
        password = request.form["password"]

        connection = None
        cursor = None

        try:
            connection = get_db_connection()
            cursor = connection.cursor(dictionary=True)

            query = """
                SELECT *
                FROM users
                WHERE email = %s
            """

            cursor.execute(query, (email,))
            user = cursor.fetchone()

            if user and check_password_hash(
                user["password"],
                password
            ):

                session.clear()
                session["user_id"] = user["id"]
                session["user_name"] = user["full_name"]

                return redirect(url_for("dashboard"))

            return "Invalid email or password.", 401

        except Exception:
            app.logger.exception("Login failed")
            return "Login failed. Please try again.", 500

        finally:
            if cursor:
                cursor.close()

            if connection:
                connection.close()

    return render_template("login.html")


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:
        return redirect(url_for("login"))

    return render_template(
        "dashboard.html",
        name=session["user_name"]
    )


# =========================================================
# COMMON HEALTH ASSESSMENT
# =========================================================

@app.route("/assessment", methods=["GET", "POST"])
def assessment():

    if "user_id" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":

        try:
            age = int(request.form["age"])
            gender = request.form["gender"]
            bmi = float(request.form["bmi"])
            systolic_bp = int(request.form["systolic_bp"])
            diastolic_bp = int(request.form["diastolic_bp"])
            physical_activity = int(request.form["physical_activity"])
            family_diabetes = int(request.form["family_diabetes"])
            family_kidney = int(request.form["family_kidney"])
            smoking = int(request.form["smoking"])
            alcohol = int(request.form["alcohol"])
            fatigue = int(request.form["fatigue"])
            edema = int(request.form["edema"])

            # Preliminary rule-based screening

            diabetes_score = 0
            heart_score = 0
            ckd_score = 0

            # Diabetes indicators

            if bmi >= 30:
                diabetes_score += 2

            if family_diabetes == 1:
                diabetes_score += 2

            if physical_activity < 150:
                diabetes_score += 1

            # Cardiovascular indicators

            if bmi >= 30:
                heart_score += 1

            if physical_activity < 150:
                heart_score += 1

            if smoking == 1:
                heart_score += 2

            if alcohol == 1:
                heart_score += 1

            if systolic_bp >= 140:
                heart_score += 2

            if diastolic_bp >= 90:
                heart_score += 1

            # CKD indicators

            if family_kidney == 1:
                ckd_score += 2

            if systolic_bp >= 140:
                ckd_score += 1

            if diastolic_bp >= 90:
                ckd_score += 1

            if edema == 1:
                ckd_score += 2

            if fatigue == 1:
                ckd_score += 1

            scores = {
                "diabetes": diabetes_score,
                "heart": heart_score,
                "ckd": ckd_score
            }

            selected_disease = max(scores, key=scores.get)

            session["screening_data"] = {
                "age": age,
                "gender": gender,
                "bmi": bmi,
                "systolic_bp": systolic_bp,
                "diastolic_bp": diastolic_bp,
                "physical_activity": physical_activity,
                "family_diabetes": family_diabetes,
                "family_kidney": family_kidney,
                "smoking": smoking,
                "alcohol": alcohol,
                "fatigue": fatigue,
                "edema": edema
            }

            session["screening_scores"] = scores

            if selected_disease == "diabetes":
                return redirect(url_for("diabetes"))

            elif selected_disease == "heart":
                return redirect(url_for("heart"))

            return redirect(url_for("ckd"))

        except Exception:
            app.logger.exception("Common assessment failed")
            return "Assessment failed. Please check your entered values.", 400

    return render_template("assessment.html")


# =========================================================
# DIABETES ASSESSMENT + PREDICTION
# =========================================================

@app.route("/diabetes", methods=["GET", "POST"])
def diabetes():

    if "user_id" not in session:
        return redirect(url_for("login"))

    screening_data = session.get("screening_data", {})

    if request.method == "POST":

        try:
            age = int(request.form["age"])
            gender = request.form["gender"]
            bmi = float(request.form["bmi"])

            waist_to_hip_ratio = float(
                request.form["waist_to_hip_ratio"]
            )

            systolic_bp = int(request.form["systolic_bp"])

            family_history_diabetes = int(
                request.form["family_history_diabetes"]
            )

            physical_activity_minutes_per_week = int(
                request.form["physical_activity_minutes_per_week"]
            )

            smoking_status = request.form["smoking_status"]

            glucose_fasting = float(
                request.form["glucose_fasting"]
            )

            glucose_postprandial = float(
                request.form["glucose_postprandial"]
            )

            hba1c = float(request.form["hba1c"])

            input_data = {
                "age": age,
                "gender": gender,
                "bmi": bmi,
                "waist_to_hip_ratio": waist_to_hip_ratio,
                "systolic_bp": systolic_bp,
                "family_history_diabetes": family_history_diabetes,
                "physical_activity_minutes_per_week":
                    physical_activity_minutes_per_week,
                "smoking_status": smoking_status,
                "glucose_fasting": glucose_fasting,
                "glucose_postprandial": glucose_postprandial,
                "hba1c": hba1c
            }

            input_df = pd.DataFrame([input_data])

            prediction = int(
                diabetes_model.predict(input_df)[0]
            )

            probability = round(
                float(diabetes_model.predict_proba(input_df)[0][1] * 100),
                2
            )

            prediction_text = (
                "Higher Diabetes Risk"
                if prediction == 1
                else "Lower Diabetes Risk"
            )

            if probability < 30:
                risk_level = "Low"
            elif probability < 60:
                risk_level = "Moderate"
            else:
                risk_level = "High"

            session["report_inputs"] = {
                "Age (years)": age,
                "Gender": gender,
                "BMI": bmi,
                "Waist-to-Hip Ratio": waist_to_hip_ratio,
                "Systolic Blood Pressure (mmHg)": systolic_bp,
                "Family History of Diabetes":
                    "Yes" if family_history_diabetes == 1 else "No",
                "Physical Activity (minutes/week)":
                    physical_activity_minutes_per_week,
                "Smoking Status": smoking_status,
                "Fasting Glucose": glucose_fasting,
                "Postprandial Glucose": glucose_postprandial,
                "HbA1c (%)": hba1c
            }

            session["prediction_result"] = {
                "disease": "Diabetes",
                "prediction": prediction_text,
                "probability": probability,
                "risk_level": risk_level
            }

            connection = get_db_connection()

            try:
                cursor = connection.cursor()

                query = """
                    INSERT INTO assessment_history
                    (user_id, disease, prediction, probability, risk_level)
                    VALUES (%s, %s, %s, %s, %s)
                """

                values = (
                    int(session["user_id"]),
                    "Diabetes",
                    prediction_text,
                    probability,
                    risk_level
                )

                cursor.execute(query, values)
                connection.commit()

            finally:
                cursor.close()
                connection.close()

            return redirect(url_for("result"))

        except Exception:
            app.logger.exception("Diabetes prediction failed")
            return "Diabetes prediction failed. Please check your inputs.", 400

    return render_template(
        "diabetes.html",
        screening_data=screening_data
    )


# =========================================================
# HEART / CARDIOVASCULAR ASSESSMENT + PREDICTION
# =========================================================

@app.route("/heart", methods=["GET", "POST"])
def heart():

    if "user_id" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":

        try:
            age_years = float(request.form["age_years"])
            gender = int(request.form["gender"])
            height = float(request.form["height"])
            weight = float(request.form["weight"])
            bmi = float(request.form["bmi"])
            ap_hi = int(request.form["ap_hi"])
            ap_lo = int(request.form["ap_lo"])
            cholesterol = int(request.form["cholesterol"])
            gluc = int(request.form["gluc"])
            smoke = int(request.form["smoke"])
            alco = int(request.form["alco"])
            active = int(request.form["active"])

            if not (70 <= ap_hi <= 250):
                raise ValueError("Systolic BP must be between 70 and 250.")

            if not (40 <= ap_lo <= 150):
                raise ValueError("Diastolic BP must be between 40 and 150.")

            if ap_hi <= ap_lo:
                raise ValueError(
                    "Systolic BP must be greater than diastolic BP."
                )

            if not (120 <= height <= 220):
                raise ValueError("Check the height entered.")

            if not (30 <= weight <= 200):
                raise ValueError("Check the weight entered.")

            if not (12 <= bmi <= 60):
                raise ValueError("BMI must be between 12 and 60.")

            input_data = {
                "age_years": age_years,
                "gender": gender,
                "height": height,
                "weight": weight,
                "bmi": bmi,
                "ap_hi": ap_hi,
                "ap_lo": ap_lo,
                "cholesterol": cholesterol,
                "gluc": gluc,
                "smoke": smoke,
                "alco": alco,
                "active": active
            }

            input_df = pd.DataFrame([input_data])

            prediction = int(
                heart_model.predict(input_df)[0]
            )

            probability = round(
                float(heart_model.predict_proba(input_df)[0][1] * 100),
                2
            )

            prediction_text = (
                "Higher Cardiovascular Risk"
                if prediction == 1
                else "Lower Cardiovascular Risk"
            )

            if probability <= 30:
                risk_level = "Low"
            elif probability <= 60:
                risk_level = "Moderate"
            else:
                risk_level = "High"

            session["prediction_result"] = {
                "disease": "Cardiovascular Disease",
                "prediction": prediction_text,
                "probability": probability,
                "risk_level": risk_level
            }

            session["report_inputs"] = {
                "Age (years)": age_years,
                "Gender": "Female" if gender == 1 else "Male",
                "Height (cm)": height,
                "Weight (kg)": weight,
                "BMI": bmi,
                "Systolic Blood Pressure (mmHg)": ap_hi,
                "Diastolic Blood Pressure (mmHg)": ap_lo,
                "Cholesterol Level": {
                    1: "Normal",
                    2: "Above Normal",
                    3: "Well Above Normal"
                }.get(cholesterol, cholesterol),
                "Glucose Level": {
                    1: "Normal",
                    2: "Above Normal",
                    3: "Well Above Normal"
                }.get(gluc, gluc),
                "Smoking": "Yes" if smoke == 1 else "No",
                "Alcohol Consumption": "Yes" if alco == 1 else "No",
                "Physical Activity": "Yes" if active == 1 else "No"
            }

            connection = get_db_connection()

            try:
                cursor = connection.cursor()

                query = """
                    INSERT INTO assessment_history
                    (user_id, disease, prediction, probability, risk_level)
                    VALUES (%s, %s, %s, %s, %s)
                """

                values = (
                    int(session["user_id"]),
                    "Cardiovascular Disease",
                    prediction_text,
                    probability,
                    risk_level
                )

                cursor.execute(query, values)
                connection.commit()

            finally:
                cursor.close()
                connection.close()

            return redirect(url_for("result"))

        except Exception:
            app.logger.exception("Heart prediction failed")
            return "Heart prediction failed. Please check your inputs.", 400

    return render_template("heart.html")


# =========================================================
# CKD ASSESSMENT AND PREDICTION
# =========================================================

@app.route("/ckd", methods=["GET", "POST"])
def ckd():

    if "user_id" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":

        try:
            features = [
                "Age",
                "Gender",
                "BMI",
                "FamilyHistoryKidneyDisease",
                "FamilyHistoryHypertension",
                "FamilyHistoryDiabetes",
                "PreviousAcuteKidneyInjury",
                "UrinaryTractInfections",
                "SystolicBP",
                "DiastolicBP",
                "FastingBloodSugar",
                "HbA1c",
                "SerumCreatinine",
                "BUNLevels",
                "GFR",
                "ProteinInUrine",
                "ACR",
                "HemoglobinLevels",
                "Edema"
            ]

            input_data = {}

            for feature in features:
                input_data[feature] = float(
                    request.form[feature]
                )

            binary_features = [
                "Gender",
                "FamilyHistoryKidneyDisease",
                "FamilyHistoryHypertension",
                "FamilyHistoryDiabetes",
                "PreviousAcuteKidneyInjury",
                "UrinaryTractInfections",
                "Edema"
            ]

            for feature in binary_features:
                if input_data[feature] not in (0, 1):
                    raise ValueError(
                        f"Invalid value for {feature}."
                    )

            if not 18 <= input_data["Age"] <= 120:
                raise ValueError("Age must be between 18 and 120.")

            if not 12 <= input_data["BMI"] <= 60:
                raise ValueError("BMI must be between 12 and 60.")

            if not 70 <= input_data["SystolicBP"] <= 250:
                raise ValueError("Check systolic blood pressure.")

            if not 40 <= input_data["DiastolicBP"] <= 150:
                raise ValueError("Check diastolic blood pressure.")

            if input_data["SystolicBP"] <= input_data["DiastolicBP"]:
                raise ValueError(
                    "Systolic BP must be greater than diastolic BP."
                )

            input_df = pd.DataFrame(
                [[input_data[f] for f in features]],
                columns=features
            )

            prediction = int(
                ckd_model.predict(input_df)[0]
            )

            if hasattr(ckd_model, "predict_proba"):
                model_classes = list(ckd_model.classes_)
                positive_index = model_classes.index(1)

                probability = float(
                    ckd_model.predict_proba(input_df)[0][positive_index]
                    * 100
                )
            else:
                raise ValueError(
                    "The CKD model does not provide probabilities."
                )

            probability = round(probability, 2)

            prediction_text = (
                "Higher CKD Risk"
                if prediction == 1
                else "Lower CKD Risk"
            )

            if probability <= 30:
                risk_level = "Low"
            elif probability <= 60:
                risk_level = "Moderate"
            else:
                risk_level = "High"

            session["report_inputs"] = {
                "Age (years)": input_data["Age"],
                "Gender": (
                    "Female" if input_data["Gender"] == 0 else "Male"
                ),
                "BMI": input_data["BMI"],
                "Family History of Kidney Disease": (
                    "Yes" if input_data["FamilyHistoryKidneyDisease"] == 1 else "No"
                ),
                "Family History of Hypertension": (
                    "Yes" if input_data["FamilyHistoryHypertension"] == 1 else "No"
                ),
                "Family History of Diabetes": (
                    "Yes" if input_data["FamilyHistoryDiabetes"] == 1 else "No"
                ),
                "Previous Acute Kidney Injury": (
                    "Yes" if input_data["PreviousAcuteKidneyInjury"] == 1 else "No"
                ),
                "Urinary Tract Infections": (
                    "Yes" if input_data["UrinaryTractInfections"] == 1 else "No"
                ),
                "Systolic Blood Pressure (mmHg)": input_data["SystolicBP"],
                "Diastolic Blood Pressure (mmHg)": input_data["DiastolicBP"],
                "Fasting Blood Sugar": input_data["FastingBloodSugar"],
                "HbA1c (%)": input_data["HbA1c"],
                "Serum Creatinine": input_data["SerumCreatinine"],
                "BUN Levels": input_data["BUNLevels"],
                "GFR": input_data["GFR"],
                "Protein in Urine": input_data["ProteinInUrine"],
                "Albumin-to-Creatinine Ratio (ACR)": input_data["ACR"],
                "Hemoglobin Levels": input_data["HemoglobinLevels"],
                "Edema": (
                    "Yes" if input_data["Edema"] == 1 else "No"
                )
            }

            session["prediction_result"] = {
                "disease": "Chronic Kidney Disease",
                "prediction": prediction_text,
                "probability": probability,
                "risk_level": risk_level
            }

            connection = get_db_connection()

            try:
                cursor = connection.cursor()

                query = """
                    INSERT INTO assessment_history
                    (user_id, disease, prediction, probability, risk_level)
                    VALUES (%s, %s, %s, %s, %s)
                """

                values = (
                    int(session["user_id"]),
                    "Chronic Kidney Disease",
                    prediction_text,
                    probability,
                    risk_level
                )

                cursor.execute(query, values)
                connection.commit()

            finally:
                cursor.close()
                connection.close()

            return redirect(url_for("result"))

        except Exception:
            app.logger.exception("CKD prediction failed")
            return "CKD prediction failed. Please check your inputs.", 400

    return render_template("ckd.html")


# =========================================================
# RESULT
# =========================================================

@app.route("/result")
def result():

    if "user_id" not in session:
        return redirect(url_for("login"))

    result_data = session.get("prediction_result")

    if not result_data:
        return redirect(url_for("dashboard"))

    return render_template(
        "result.html",
        result=result_data
    )


# =========================================================
# DOWNLOAD PDF HEALTH ASSESSMENT REPORT
# =========================================================

@app.route("/download_report")
def download_report():

    if "user_id" not in session:
        return redirect(url_for("login"))

    result_data = session.get("prediction_result")
    report_inputs = session.get("report_inputs")

    if not result_data or not report_inputs:
        return redirect(url_for("dashboard"))

    pdf_buffer = BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "HealthReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#174ea6"),
        fontSize=18,
        leading=23,
        spaceAfter=12
    )

    heading_style = ParagraphStyle(
        "HealthReportHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#174ea6"),
        spaceBefore=12,
        spaceAfter=8
    )

    body_style = styles["BodyText"]

    story = []

    story.append(
        Paragraph(
            "AI-Powered Health Risk Assessment Report",
            title_style
        )
    )

    story.append(
        Paragraph(
            "Multi-Disease Prediction System",
            body_style
        )
    )

    story.append(Spacer(1, 12))

    story.append(
        Paragraph("Assessment Information", heading_style)
    )

    report_date = datetime.now().strftime("%d-%m-%Y %I:%M %p")

    details_data = [
        ["Disease Category", str(result_data.get("disease", "N/A"))],
        ["Report Generated", report_date]
    ]

    details_table = Table(
        details_data,
        colWidths=[160, 340]
    )

    details_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1),
         colors.HexColor("#eaf2ff")),
        ("TEXTCOLOR", (0, 0), (0, -1),
         colors.HexColor("#174ea6")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(details_table)
    story.append(Spacer(1, 10))

    story.append(
        Paragraph("Assessment Input Values", heading_style)
    )

    disease_name = str(
        result_data.get("disease", "")
    ).lower()

    if "diabetes" in disease_name:

        reference_values = {
            "Age (years)": "Adult reference; individual context matters",
            "BMI": "18.5–24.9 kg/m²",
            "Family History of Diabetes": "No family history is a lower-risk reference",
            "Fasting Glucose": "70–99 mg/dL (fasting adult reference)",
            "Gender": "Not applicable",
            "HbA1c (%)": "Below 5.7% (adult reference)",
            "Physical Activity (minutes/week)": "Aim for at least 150 min/week of moderate activity",
            "Postprandial Glucose": "Below 140 mg/dL at 2 hours after a meal is a general reference",
            "Smoking Status": "Avoid smoking and tobacco",
            "Systolic Blood Pressure (mmHg)": "Below 120 mmHg is optimal",
            "Waist-to-Hip Ratio": "Generally below 0.85 for women and 0.90 for men"
        }

    elif "cardiovascular" in disease_name or "heart" in disease_name:

        reference_values = {
            "Age (years)": "Adult reference; individual context matters",
            "Alcohol Consumption": "Avoiding alcohol is safest for health",
            "BMI": "18.5–24.9 kg/m²",
            "Cholesterol Level": "Interpret using a lipid profile and clinical context",
            "Diastolic Blood Pressure (mmHg)": "Below 80 mmHg is optimal",
            "Gender": "Not applicable",
            "Glucose Level": "Depends on fasting/random test and laboratory range",
            "Height (cm)": "Varies by age, sex, and individual",
            "Physical Activity": "Aim for at least 150 min/week of moderate activity",
            "Smoking": "Avoid smoking and tobacco",
            "Systolic Blood Pressure (mmHg)": "Below 120 mmHg is optimal",
            "Weight (kg)": "Interpret in relation to height and individual context"
        }

    elif (
        "ckd" in disease_name
        or "kidney" in disease_name
        or "renal" in disease_name
    ):

        reference_values = {
            "Age (years)": "Adult reference; individual context matters",
            "Gender": "Not applicable",
            "BMI": "18.5–24.9 kg/m²",
            "Family History of Kidney Disease": "No family history is a lower-risk reference",
            "Family History of Hypertension": "No family history is a lower-risk reference",
            "Family History of Diabetes": "No family history is a lower-risk reference",
            "Previous Acute Kidney Injury": "No previous episode",
            "Urinary Tract Infections": "No active/recurrent infection",
            "Systolic Blood Pressure (mmHg)": "Below 120 mmHg is optimal",
            "Diastolic Blood Pressure (mmHg)": "Below 80 mmHg is optimal",
            "Fasting Blood Sugar": "70–99 mg/dL (fasting adult reference)",
            "HbA1c (%)": "Below 5.7% (adult reference)",
            "Serum Creatinine": "Use the laboratory's reference range",
            "BUN Levels": "Typically 7–20 mg/dL; laboratory ranges vary",
            "GFR": "90 or above mL/min/1.73 m² is generally normal",
            "Protein in Urine": "Normally negative; test method matters",
            "Albumin-to-Creatinine Ratio (ACR)": "Below 30 mg/g",
            "Hemoglobin Levels": "Depends on age, sex, and laboratory range",
            "Edema": "No swelling"
        }

    else:

        reference_values = {
            "Age (years)": "Adult reference; individual context matters",
            "BMI": "18.5–24.9 kg/m²",
            "Systolic Blood Pressure (mmHg)": "Below 120 mmHg is optimal",
            "Diastolic Blood Pressure (mmHg)": "Below 80 mmHg is optimal",
            "Gender": "Not applicable"
        }

    input_rows = [
        ["Parameter", "Entered Value", "Normal Value"]
    ]

    for label, value in report_inputs.items():

        reference_value = reference_values.get(
            label,
            "Refer to an appropriate clinical or laboratory reference"
        )

        input_rows.append([
            Paragraph(escape(str(label)), body_style),
            Paragraph(escape(str(value)), body_style),
            Paragraph(escape(str(reference_value)), body_style)
        ])

    input_table = Table(
        input_rows,
        colWidths=[155, 100, 245],
        repeatRows=1
    )

    input_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#174ea6")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
            colors.white,
            colors.HexColor("#f5f8fc")
        ])
    ]))

    story.append(input_table)
    story.append(Spacer(1, 12))

    story.append(
        Paragraph("Prediction Results", heading_style)
    )

    result_rows = [
        ["Result Parameter", "Value"],
        ["Prediction", str(result_data.get("prediction", "N/A"))],
        [
            "Estimated Model Probability",
            f'{result_data.get("probability", "N/A")}%'
        ],
        [
            "Application Risk Category",
            str(result_data.get("risk_level", "N/A"))
        ]
    ]

    result_table = Table(
        result_rows,
        colWidths=[270, 230]
    )

    result_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#174ea6")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(result_table)
    story.append(Spacer(1, 15))

    story.append(
        Paragraph("Important Medical Disclaimer", heading_style)
    )

    disclaimer = (
        "This report provides a preliminary machine-learning-based "
        "health risk assessment. It is not a medical diagnosis and "
        "does not replace professional medical advice, examination, "
        "or laboratory interpretation. Model probabilities and "
        "application risk categories are estimates and are not "
        "validated clinical thresholds. Please consult a qualified "
        "healthcare professional for appropriate evaluation."
    )

    story.append(
        Paragraph(escape(disclaimer), body_style)
    )

    document.build(story)
    pdf_buffer.seek(0)

    disease_name = (
        str(result_data.get("disease", "Health"))
        .lower()
        .replace(" ", "_")
    )

    return send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"{disease_name}_assessment_report.pdf"
    )


# =========================================================
# ASSESSMENT HISTORY
# =========================================================

@app.route("/history")
def history():

    if "user_id" not in session:
        return redirect(url_for("login"))

    connection = get_db_connection()

    try:
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT id, disease, prediction, probability,
                   risk_level, created_at
            FROM assessment_history
            WHERE user_id = %s
            ORDER BY created_at DESC
        """

        cursor.execute(
            query,
            (int(session["user_id"]),)
        )

        history_records = cursor.fetchall()

    finally:
        cursor.close()
        connection.close()

    return render_template(
        "history.html",
        history_records=history_records
    )


# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(
        debug=False
    )
