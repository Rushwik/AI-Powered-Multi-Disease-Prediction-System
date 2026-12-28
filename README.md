# AI-Powered Intelligent Health Risk Assessment and Multi-Disease Prediction System

An integrated machine learning-based web application for preliminary health risk assessment and prediction of **Diabetes, Heart Disease, and Chronic Kidney Disease (CKD)** using five classification algorithms.

## Project Overview

The **AI-Powered Intelligent Health Risk Assessment and Multi-Disease Prediction System** is an M.Tech research project developed to explore the application of machine learning in healthcare risk assessment.

The system integrates three disease-specific prediction tasks into a single web-based platform. It uses clinical, demographic, physiological, and lifestyle-related attributes to estimate potential disease risks.

Five machine learning algorithms are implemented and comparatively evaluated for each disease prediction task. The experimental results are integrated into a Flask-based web application with a MySQL database.

The system is intended for preliminary health-risk screening and awareness. It does not replace professional medical consultation or clinical diagnosis.

## Diseases Covered

1. **Diabetes Prediction**
   - Uses demographic, clinical, and lifestyle-related attributes.
   - Target variable: `diagnosed_diabetes`.

2. **Heart Disease Prediction**
   - Uses cardiovascular, physiological, and lifestyle-related attributes.
   - Target variable: `cardio`.

3. **Chronic Kidney Disease Prediction**
   - Uses kidney-function indicators, clinical measurements, and health-related attributes.
   - Target variable: `Diagnosis`.

## Machine Learning Algorithms

Five supervised machine learning algorithms are implemented and compared across the three disease prediction datasets.

| Algorithm | Description |
|---|---|
| Logistic Regression | Probability-based classification |
| Decision Tree | Tree-based classification |
| Random Forest | Ensemble learning using multiple decision trees |
| Linear Support Vector Machine | Classification using a linear decision boundary |
| XGBoost | Gradient-boosted decision tree ensemble |

## Dataset Information

The project uses three separate datasets:

| Dataset | Records | Features |
|---|---:|---:|
| Diabetes | 100,000 | 31 |
| Heart Disease | 70,000 | 13 |
| CKD | 1,659 | 54 |

The selected model input features differ from the total number of columns available in each dataset.

**Note:** Dataset files are not necessarily included in this repository. Their availability and redistribution permissions should be checked before uploading them.

## Data Preprocessing

The experimental workflow includes:

- Dataset loading and inspection.
- Selection of input features and target variables.
- Missing target-value handling.
- Categorical feature encoding.
- Numerical feature scaling.
- Heart dataset filtering for unrealistic measurements.
- Stratified training and testing split.
- Class-weighting techniques for CKD class imbalance.

## Model Training and Evaluation

The model comparison uses an 80:20 training and testing split with `random_state=42` and stratification.

The algorithms are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- ROC Curve

## Experimental Results

The following are the headline accuracy results reported in the project's research work.

| Disease | Reported Best Model | Accuracy |
|---|---|---:|
| Diabetes | Random Forest | 91.99% |
| Heart Disease | XGBoost | 73.52% |
| CKD | Random Forest | 91.57% |

The experimental results indicate that the best-performing algorithm varies depending on the disease dataset and evaluation metric.

These values represent results on the selected experimental datasets and should not be interpreted as clinical performance guarantees.

## Technology Stack

**Programming Language**
- Python

**Backend**
- Flask

**Frontend**
- HTML
- CSS
- Bootstrap
- JavaScript

**Database**
- MySQL

**Machine Learning and Data Processing**
- Scikit-learn
- XGBoost
- Pandas
- NumPy

**Development Environment**
- Visual Studio Code
- Jupyter Notebook

## System Architecture

The application follows an integrated architecture consisting of:

1. Frontend interface for user interaction.
2. Flask backend for application logic and prediction requests.
3. Disease-specific machine learning models.
4. MySQL database for user and prediction-related records.

### Application Workflow

```text
              User
               |
               v
        Registration / Login
               |
               v
           Dashboard
               |
               v
        Select Disease
               |
       +-------+-------+
       |       |       |
       v       v       v
    Diabetes  Heart   CKD
             Disease
       |       |       |
       +-------+-------+
               |
               v
        Input Processing
               |
               v
       Machine Learning Model
               |
               v
        Prediction Result
               |
               v
       MySQL Prediction History
```

## Web Application Modules

- **User Authentication:** Registration and login functionality.
- **Dashboard:** Central interface for accessing disease prediction modules.
- **Disease Selection:** Selection of diabetes, heart disease, or CKD assessment.
- **Health Assessment:** Disease-specific input forms.
- **Prediction:** Processing of input attributes using the corresponding machine learning model.
- **Result Presentation:** Display of prediction outcomes.
- **Prediction History:** Access to previously recorded assessment results.

## Project Structure

The following is a suggested repository organization. Adjust the filenames to match your actual project.

```text
AI-Powered-Multi-Disease-Prediction-System/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── diabetes/
│   ├── heart_disease/
│   └── ckd/
│
├── datasets/
│   └── README.md
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── templates/
│
├── notebooks/
│
├── database/
│
├── results/
│   ├── confusion_matrices/
│   ├── roc_curves/
│   └── comparison_graphs/
│
└── docs/
    └── project_documentation/
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Rushwik/AI-Powered-Multi-Disease-Prediction-System.git
```

### 2. Navigate to the Project Directory

```bash
cd AI-Powered-Multi-Disease-Prediction-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure MySQL

Create the project database:

```sql
CREATE DATABASE multidisease_db;
```

Configure your database connection using your local credentials. Do not upload passwords or database credentials to GitHub.

### 6. Configure Project Files

Place the required datasets and trained model files in their corresponding directories. Ensure that the application configuration points to the correct file locations.

### 7. Run the Application

Use the actual Flask entry-point file configured in your project. For example:

```bash
python app.py
```

Open the local address displayed by Flask in your browser.

## Research Contribution

The major contribution of this project is the comparative evaluation of five machine learning algorithms across three different disease prediction tasks within a unified experimental framework.

The project also demonstrates the integration of disease-specific machine learning models into a single Flask and MySQL web application.

## Future Scope

- Evaluation using larger and more diverse clinical datasets.
- External validation of the prediction models.
- Exploration of additional machine learning and deep learning algorithms.
- Integration of Explainable AI techniques.
- Improvements in data privacy and security.
- Investigation of electronic health record integration.

## Academic Project Information

**Project Title:** AI-Powered Intelligent Health Risk Assessment and Multi-Disease Prediction Using Machine Learning

**Degree:** Master of Technology (M.Tech)

**Specialization:** Computer Science and Engineering – Artificial Intelligence and Machine Learning

**Institution:** Chandigarh University

**Academic Year:** 2026–2027

**Developed by:** Nelapati Rushwik Kumar

## Disclaimer

This project is developed for academic and research purposes. The predictions generated by the system are intended for preliminary health-risk assessment only. They must not be considered a medical diagnosis or a substitute for professional medical advice.

## License

This repository is intended for academic and educational purposes. Add an appropriate license after confirming the ownership and redistribution permissions of the source code, datasets, and other included materials.
