# Employee Attrition Prediction Project

## 1. Project Goal

Build an end-to-end MLOps project that predicts whether an employee is likely to leave the company.

This project should follow the same structure and engineering style as the current repository:

- modular Python pipeline
- train/test data ingestion
- preprocessing and feature engineering
- model training and comparison
- MLflow experiment tracking
- Feast feature store integration
- Flask prediction API
- local artifacts and logs
- optional DVC-based data/model versioning

The target variable is:

- `Attrition = Yes/No`

This is a binary classification problem.

---

## 2. Why This Project Is Good

This is a strong next project because it fits your existing repository design very well.

It lets you demonstrate:

- practical business use case
- HR analytics understanding
- classification pipeline design
- feature engineering on tabular data
- experiment tracking
- feature store usage
- API-based model serving
- production-style project structure

This project is also easier to explain in interviews than many generic ML demos.

---

## 3. Business Context

Employee attrition is expensive for companies. When employees leave, the organization loses:

- hiring cost
- onboarding cost
- training cost
- team productivity
- domain knowledge

The goal of this system is to help HR and leadership identify attrition risk early, so they can take action such as:

- role adjustment
- compensation review
- workload balancing
- career growth planning
- manager intervention

---

## 4. Problem Statement

Predict whether an employee is likely to leave the company using features such as:

- age
- department
- business travel
- distance from home
- education
- environment satisfaction
- job role
- job level
- monthly income
- overtime
- performance rating
- total working years
- years at company
- years with current manager
- work-life balance

Target column:

- `Attrition`

Expected labels:

- `Yes`
- `No`

---

## 5. Recommended Dataset

Use a structured employee HR dataset from Kaggle or IBM HR Analytics.

Recommended dataset type:

- IBM HR Analytics Employee Attrition & Performance

Typical columns:

- `Age`
- `BusinessTravel`
- `DailyRate`
- `Department`
- `DistanceFromHome`
- `Education`
- `EducationField`
- `EnvironmentSatisfaction`
- `Gender`
- `JobInvolvement`
- `JobLevel`
- `JobRole`
- `JobSatisfaction`
- `MaritalStatus`
- `MonthlyIncome`
- `NumCompaniesWorked`
- `OverTime`
- `PercentSalaryHike`
- `PerformanceRating`
- `StockOptionLevel`
- `TotalWorkingYears`
- `TrainingTimesLastYear`
- `WorkLifeBalance`
- `YearsAtCompany`
- `YearsInCurrentRole`
- `YearsSinceLastPromotion`
- `YearsWithCurrManager`
- `Attrition`

Store the cleaned data in:

- `data-source/employee_attrition_clean.csv`

---

## 6. Stakeholders and Their Responsibilities

### 6.1 Business Stakeholders

#### HR Team

Responsibilities:

- define the business problem
- explain attrition pain points
- confirm which employee fields can be used
- validate whether predictions are useful

Technology involvement:

- dashboard review
- API output review
- business metric interpretation

#### HR Leadership / Management

Responsibilities:

- decide what action should happen when risk is high
- approve project goals and success criteria
- define acceptable false positive / false negative tradeoff

Technology involvement:

- business KPI review
- monitoring report consumption

---

### 6.2 Data and Engineering Stakeholders

#### Data Analyst

Responsibilities:

- inspect the raw dataset
- perform EDA
- identify missing values and outliers
- understand feature distributions
- detect possible bias in employee groups
- prepare the cleaned dataset

Technology:

- Jupyter Notebook
- Pandas
- Matplotlib
- Seaborn

Primary deliverables:

- `EDA.ipynb`
- cleaned CSV
- data quality observations

#### Data Scientist / ML Engineer

Responsibilities:

- define target and features
- build preprocessing logic
- train and compare models
- choose evaluation metrics
- tune hyperparameters
- save trained model and preprocessor
- register experiments in MLflow

Technology:

- Python
- scikit-learn
- Pandas
- NumPy
- MLflow
- Feast

Primary deliverables:

- `src/components/data_transformation.py`
- `src/components/model_trainer.py`
- `artifacts/`
- `mlruns/`

#### MLOps Engineer

Responsibilities:

- organize project structure
- manage reproducible pipeline execution
- integrate MLflow
- integrate Feast feature store
- manage DVC versioning for data and artifacts
- define serving and deployment flow
- add logging and monitoring hooks

Technology:

- Python
- DVC
- MLflow
- Feast
- Flask
- Git

Primary deliverables:

- reproducible training pipeline
- versioned data/model workflow
- prediction API
- monitoring logic

#### Backend Engineer

Responsibilities:

- build prediction API
- define request/response schema
- handle input validation
- expose health and prediction endpoints
- support integration with frontend or dashboard

Technology:

- Flask
- Requests
- JSON

Primary deliverables:

- `app.py`
- `app-test-request.py`

#### QA / Tester

Responsibilities:

- test pipeline execution
- test prediction API
- test bad inputs and edge cases
- verify artifacts are created correctly
- check logs and error handling

Technology:

- pytest or simple Python test scripts
- requests

Primary deliverables:

- API test cases
- pipeline validation report

---

## 7. Suggested Technology Stack

Core stack:

- `Python` for the entire pipeline
- `Pandas` for dataset handling
- `NumPy` for array operations
- `scikit-learn` for preprocessing and modeling
- `Matplotlib` and `Seaborn` for EDA and visual reporting
- `MLflow` for experiment tracking and model logging
- `Feast` for feature store
- `Flask` for inference API
- `DVC` for data and artifact versioning
- `Git` for source control

Optional improvements:

- `pytest` for testing
- `Docker` for containerization
- `GitHub Actions` for CI/CD
- `Evidently` for model/data monitoring

---

## 8. Project Architecture

Follow the same repo style as your current project.

### 8.1 Recommended Folder Structure

```text
employee-attrition-prediction/
├── app.py
├── app-test-request.py
├── EDA.ipynb
├── README.md
├── requirements.txt
├── setup.py
├── file-setup.sh
├── data-source/
│   └── employee_attrition_clean.csv
├── artifacts/
│   ├── data_ingestion/
│   ├── data_transformation/
│   └── model_trainer/
├── feature_repo/
│   ├── feature_store.yaml
│   └── data/
├── logs/
├── mlruns/
├── src/
│   ├── __init__.py
│   ├── exception.py
│   ├── logger.py
│   ├── utils.py
│   ├── components/
│   │   ├── __init__.py
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   ├── model_trainer.py
│   │   └── model_monitoring.py
│   └── pipelines/
│       ├── __init__.py
│       ├── training_pipeline.py
│       └── prediction_pipeline.py
└── .dvc/
```

---

## 9. Mapping This Project to Your Existing Repo

Use your current repo as the template and replace the income use case with attrition.

### 9.1 Replace These Business Concepts

- income prediction -> employee attrition prediction
- income dataset -> employee HR dataset
- target `income` -> target `Attrition`
- `<=50K / >50K` -> `No / Yes`

### 9.2 Keep These Engineering Concepts

- modular `src/components` design
- separate training and prediction pipelines
- artifact saving
- experiment tracking
- API serving
- structured logging
- feature store integration

---

## 10. Detailed Component Responsibilities

### 10.1 `src/components/data_ingestion.py`

Purpose:

- load the cleaned attrition dataset
- store raw copy under `artifacts/data_ingestion/`
- split train and test sets
- save `train.csv` and `test.csv`

Responsibilities:

- read `data-source/employee_attrition_clean.csv`
- validate target column exists
- split dataset with fixed random state
- write train/test/raw files

Technology:

- Pandas
- scikit-learn `train_test_split`

---

### 10.2 `src/components/data_transformation.py`

Purpose:

- clean and preprocess data
- separate numerical and categorical features
- build sklearn preprocessing pipeline
- save preprocessor object
- push training and testing features into Feast

Responsibilities:

- identify categorical columns
- identify numerical columns
- handle missing values
- apply scaling to numerical columns
- apply one-hot encoding to categorical columns
- transform train and test data
- save preprocessor as `.pkl`
- materialize features in Feast

Technology:

- scikit-learn `Pipeline`
- `ColumnTransformer`
- `SimpleImputer`
- `StandardScaler`
- `OneHotEncoder`
- Feast

Suggested numerical features:

- `Age`
- `DailyRate`
- `DistanceFromHome`
- `MonthlyIncome`
- `NumCompaniesWorked`
- `PercentSalaryHike`
- `TotalWorkingYears`
- `TrainingTimesLastYear`
- `YearsAtCompany`
- `YearsInCurrentRole`
- `YearsSinceLastPromotion`
- `YearsWithCurrManager`

Suggested categorical features:

- `BusinessTravel`
- `Department`
- `EducationField`
- `Gender`
- `JobRole`
- `MaritalStatus`
- `OverTime`

Target:

- `Attrition`

---

### 10.3 `src/components/model_trainer.py`

Purpose:

- train multiple classification models
- tune them
- compare metrics
- log all results in MLflow
- save the best model

Responsibilities:

- define baseline model candidates
- run hyperparameter tuning
- compute train/test metrics
- log metrics and params to MLflow
- register model artifacts
- select best model

Technology:

- scikit-learn
- MLflow
- Matplotlib

Recommended initial models:

- Logistic Regression
- Random Forest Classifier
- Decision Tree Classifier
- XGBoost or LightGBM later if needed

Recommended evaluation metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

Important note:

For attrition prediction, accuracy alone is not enough. Use recall and F1 carefully because missing a true attrition case can be costly.

---

### 10.4 `src/components/model_monitoring.py`

Purpose:

- monitor input data and prediction behavior after deployment

Responsibilities:

- track prediction counts
- detect drift in key features
- compare current input distributions with training data
- log monitoring events

Technology:

- Python
- Pandas
- logging
- optional Evidently

Example monitored fields:

- `OverTime`
- `MonthlyIncome`
- `JobRole`
- `YearsAtCompany`
- `WorkLifeBalance`

---

### 10.5 `src/pipelines/training_pipeline.py`

Purpose:

- orchestrate the full training workflow

Responsibilities:

- call ingestion
- call transformation
- call model training
- produce artifacts

Execution:

```bash
python src/pipelines/training_pipeline.py
```

---

### 10.6 `src/pipelines/prediction_pipeline.py`

Purpose:

- load saved preprocessor and model
- transform incoming data
- return attrition prediction

Responsibilities:

- define input schema class
- convert request JSON to DataFrame
- load preprocessor and model from `artifacts/`
- return prediction label

Expected output:

- `Yes` or `No`

---

### 10.7 `app.py`

Purpose:

- expose Flask API endpoints for prediction

Responsibilities:

- accept JSON request
- validate all required fields
- run prediction pipeline
- return structured JSON response

Recommended endpoints:

- `GET /health`
- `POST /predict`

Example prediction response:

```json
{
  "status": "success",
  "prediction": "Yes",
  "attrition_risk": "High"
}
```

---

## 11. Step-by-Step Implementation Plan

### Step 1. Create Project Skeleton

Create the same file/folder structure as this repository.

Use:

```bash
bash file-setup.sh
```

Then add project-specific files:

- `data-source/employee_attrition_clean.csv`
- `EDA.ipynb`
- `README.md`

---

### Step 2. Create and Activate Virtual Environment

```bash
python -m venv venv
source venv/bin/activate
```

---

### Step 3. Install Dependencies

Base dependencies:

```bash
pip install -r requirements.txt
pip install mlflow feast pyarrow flask requests
```

Recommended additional dependencies:

```bash
pip install jupyter seaborn pytest
```

Example `requirements.txt` idea:

```txt
numpy
pandas
scikit-learn
matplotlib
seaborn
dvc
kaggle
mlflow
feast
pyarrow
flask
requests
```

---

### Step 4. Perform EDA

In `EDA.ipynb`:

- inspect class balance of `Attrition`
- find missing values
- inspect categorical distributions
- inspect numerical outliers
- check correlation patterns
- choose final feature list
- export cleaned file

Output:

- `data-source/employee_attrition_clean.csv`

---

### Step 5. Build Data Ingestion

In `src/components/data_ingestion.py`:

- read cleaned CSV
- split into train and test
- save under `artifacts/data_ingestion/`

Recommended split:

- `test_size=0.2`
- `random_state=42`
- `stratify` on target if needed

---

### Step 6. Build Data Transformation

In `src/components/data_transformation.py`:

- define feature groups
- build preprocessing pipeline
- encode target if needed
- save preprocessor
- materialize features with Feast

Implementation notes:

- if target labels are strings, convert them consistently
- keep feature names clean and uniform
- handle unknown categories using `handle_unknown="ignore"`

---

### Step 7. Build Model Training

In `src/components/model_trainer.py`:

- train multiple models
- tune hyperparameters
- compute metrics
- log to MLflow
- save best model to `artifacts/model_trainer/model.pkl`

Recommended first comparison:

- Logistic Regression
- Random Forest
- Decision Tree

Possible model selection rule:

- choose highest F1 or best business-balanced recall/F1 result

---

### Step 8. Build Prediction Pipeline

In `src/pipelines/prediction_pipeline.py`:

- create custom input class
- convert payload to DataFrame
- load model and preprocessor
- produce prediction

Suggested input fields for API:

- `Age`
- `BusinessTravel`
- `Department`
- `DistanceFromHome`
- `Education`
- `EducationField`
- `Gender`
- `JobRole`
- `JobLevel`
- `JobSatisfaction`
- `MaritalStatus`
- `MonthlyIncome`
- `OverTime`
- `PercentSalaryHike`
- `PerformanceRating`
- `TotalWorkingYears`
- `WorkLifeBalance`
- `YearsAtCompany`
- `YearsInCurrentRole`
- `YearsWithCurrManager`

---

### Step 9. Build Flask API

In `app.py`:

- add `/health`
- add `/predict`
- parse request JSON
- call prediction pipeline
- return clear response

Run:

```bash
python app.py
```

Suggested local port:

- `5050`

---

### Step 10. Test the API

Create `app-test-request.py` to send sample JSON.

Run:

```bash
python app-test-request.py
```

What to test:

- valid request
- missing field
- wrong datatype
- unexpected category

---

### Step 11. Track Experiments with MLflow

Run local MLflow UI:

```bash
mlflow ui --backend-store-uri ./mlruns --port 5000
```

Track:

- model name
- hyperparameters
- train metrics
- test metrics
- best model summary
- plots

---

### Step 12. Version Data and Artifacts with DVC

Use DVC for:

- cleaned dataset
- intermediate artifacts if needed
- reproducibility

Typical flow:

```bash
dvc init
dvc add data-source/employee_attrition_clean.csv
git add data-source/employee_attrition_clean.csv.dvc .gitignore
git commit -m "Track attrition dataset with DVC"
```

---

## 12. Responsibility Matrix by Deliverable

| Deliverable | Owner | Supporting Role | Technology |
|---|---|---|---|
| Business problem definition | HR Team | HR Leadership | Documentation |
| Dataset cleaning and EDA | Data Analyst | ML Engineer | Jupyter, Pandas, Seaborn |
| Train/test pipeline | ML Engineer | MLOps Engineer | Python, scikit-learn |
| Feature store integration | MLOps Engineer | ML Engineer | Feast |
| Experiment tracking | ML Engineer | MLOps Engineer | MLflow |
| Prediction API | Backend Engineer | ML Engineer | Flask |
| Monitoring logic | MLOps Engineer | Backend Engineer | Python, logging |
| Model validation | QA | ML Engineer | pytest, requests |
| Versioning and reproducibility | MLOps Engineer | Team Lead | Git, DVC |

---

## 13. Success Criteria

The project is successful if it can:

- train from local data using a single pipeline command
- save preprocessing and model artifacts
- log experiments in MLflow
- materialize features in Feast
- serve predictions from Flask API
- return stable predictions for unseen valid input
- provide enough logging for debugging

Business success examples:

- high recall on real attrition cases
- understandable feature importance
- useful employee-risk prediction for HR review

---

## 14. Suggested API Contract

### Request Example

```json
{
  "Age": 34,
  "BusinessTravel": "Travel_Rarely",
  "Department": "Research & Development",
  "DistanceFromHome": 7,
  "Education": 3,
  "EducationField": "Life Sciences",
  "Gender": "Male",
  "JobRole": "Laboratory Technician",
  "JobLevel": 2,
  "JobSatisfaction": 4,
  "MaritalStatus": "Single",
  "MonthlyIncome": 5200,
  "OverTime": "Yes",
  "PercentSalaryHike": 14,
  "PerformanceRating": 3,
  "TotalWorkingYears": 10,
  "WorkLifeBalance": 2,
  "YearsAtCompany": 4,
  "YearsInCurrentRole": 2,
  "YearsWithCurrManager": 2
}
```

### Response Example

```json
{
  "status": "success",
  "prediction": "Yes",
  "attrition_risk": "High"
}
```

---

## 15. Recommended Development Order

Build in this order:

1. project structure
2. dataset cleaning
3. ingestion
4. transformation
5. training
6. MLflow integration
7. Feast integration
8. prediction pipeline
9. Flask API
10. tests
11. DVC tracking
12. monitoring

This order reduces confusion and keeps the project close to your current repo.

---

## 16. Possible Enhancements After MVP

- add class imbalance handling
- add ROC curve and confusion matrix logging
- add feature importance report
- add SHAP explainability
- add Docker
- add CI/CD pipeline
- add batch prediction mode
- add dashboard frontend
- add drift monitoring

---

## 17. Final Build Checklist

- dataset cleaned and stored
- project folders created
- dependencies installed
- ingestion pipeline working
- preprocessing pipeline saved
- Feast feature store working
- MLflow runs visible
- best model saved
- prediction pipeline loading artifacts correctly
- Flask API returning predictions
- request test script working
- logs generated
- DVC tracking enabled

---

## 18. Short Summary

This project should be built as a production-style HR attrition prediction system using the same repository pattern as your current income prediction project.

You already have the right base design. The main work is to:

- replace the dataset
- replace the target and features
- adapt preprocessing
- retrain models for attrition
- expose attrition predictions through the same API/pipeline pattern

If you follow this document closely, you can build the entire Employee Attrition Prediction project from this repo structure with minimal architectural changes.
