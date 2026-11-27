# SBA Loan Default Prediction System

This project develops machine learning models to predict whether Small Business Administration (SBA) loans will default or be repaid successfully. The system uses historical loan data to train various models and provides an interactive tool for predicting the risk of new loan applications.

## Project Structure

- **loan_prediction_app.py**: Interactive Streamlit web application for loan risk prediction and batch processing
- **run_streamlit_app.py**: Helper script to launch the Streamlit web application with dependency verification
- **loan_approval_predictor.py**: Class-based implementation of the best performing model (XGBoost) using selected features
- **loan_approval_api.py**: Flask REST API for making predictions via HTTP requests
- **run_api_server.py**: Helper script to launch the API server with automatic browser opening
- **predict_loan_approval.py**: Interactive command-line tool for making predictions on new loan applications
- **predict_loans_batch.py**: Batch processing tool for predicting many loan applications at once
- **models.py**: Implementations of multiple ML models (Logistic Regression, Random Forest, Decision Tree, XGBoost)
- **svm_model.py**: Separate implementation of Support Vector Machine model
- **setup.py**: Environment verification script to check dependencies and model status

## Data Preprocessing

The preprocessing pipeline includes:
- Data cleaning and handling missing values
- Feature engineering to create derived metrics
- Feature selection to identify the most important predictors
- Standardization, normalization, and encoding of categorical variables

## Models Evaluated

The following models were trained and evaluated:

| Model | Accuracy | ROC AUC |
|-------|----------|---------|
| Logistic Regression | 0.8479 | 0.8324 |
| Random Forest | 0.9295 | 0.9550 |
| Decision Tree | 0.9057 | 0.8371 |
| XGBoost | 0.9300 | 0.9599 |
| SVM | (Trained separately) | |

XGBoost was selected as the best performing model based on ROC AUC score.

## Selected Features

The most important features for predicting loan default are:
1. Term (loan duration)
2. SameState (whether bank and business are in same state)
3. UrbanRural (urban or rural location)
4. SBA_Appv (SBA approved amount)
5. ProcessingTime (loan processing time)

## How to Use

### Setting Up

Before using the system, run the setup script to check and install dependencies:

```
python setup.py
```

This will:
- Check for required packages and install missing ones
- Verify that all required scripts are present
- Check if the model is trained and ready

### Training the Models

To train all models (except SVM):
```
python models.py
```

To train SVM separately (takes longer):
```
python svm_model.py
```

### Training the XGBoost Model on Selected Features

```
python loan_approval_predictor.py
```

This will:
- Train the XGBoost model on selected features
- Evaluate model performance
- Save the model to the `loan_predictor_model` directory
- Show example prediction

### Making Predictions on New Applications

#### 1. Interactive Web Application (Streamlit)

The recommended way to explore and demonstrate the system:

```bash
streamlit run loan_prediction_app.py
```
*(or run `python run_streamlit_app.py` for automated environment and dependency checks)*

Features:
- Individual loan approval predictor with interactive sliders and real-time risk gauges
- Batch application upload and analysis via CSV
- Visual feature importance and radar chart risk assessment
- Automated risk factor identification and recommendations to improve approval probability

#### 2. Interactive Predictions (Command Line)

```bash
python predict_loan_approval.py
```

This interactive CLI tool will:
- Prompt for loan application parameters
- Provide real-time risk assessment (Low Risk / High Risk)
- Display probability of repayment vs. default
- Suggest actionable factors to improve approval chances

#### 3. Batch Predictions

For processing batches of loan applications at once:

```bash
python predict_loans_batch.py --input sample_applications.csv --output results.csv
```

Options:
- `--input`: Path to CSV file with applications to process
- `--output`: Path to save results (default: `[input_file]_predictions.csv`)
- `--threshold`: Probability threshold for approval (default: `0.5`)
- `--generate`: Generate synthetic test applications (e.g., `--generate 100`)

To generate sample test data:
```bash
python predict_loans_batch.py --generate 100 --output test_applications.csv
```

#### 4. REST API Server

For integrating predictions with existing banking platforms and third-party systems:

```bash
python run_api_server.py
```
*(or run `python loan_approval_api.py` directly)*

> Note: The API defaults to port `8080` to prevent conflicts with macOS AirPlay Receiver on port `5000`.

API Endpoints:
- `GET /`: Interactive API documentation and system status
- `GET /health`: Health check endpoint
- `GET /required_fields`: Feature definitions and schema
- `POST /predict`: Predict risk for a single loan application
- `POST /predict_batch`: Process a JSON array of applications in batch

Example API request (using curl):
```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Term": 84.0,
    "SameState": 1,
    "SBA_Percent": 75.0,
    "ProcessingTime": 30.0,
    "SBA_Appv": 150000.0,
    "UrbanRural": 1,
    "GrAppv": 200000.0,
    "NoEmp": 10,
    "RetainedJob": 5
  }'
```

## Requirements

- Python 3.9+
- pandas >= 1.5.0
- numpy >= 1.21.0
- scikit-learn >= 1.3.0
- xgboost >= 2.0.0
- joblib >= 1.3.2
- streamlit >= 1.30.0
- plotly >= 5.18.0
- flask (for REST API)
- matplotlib >= 3.5.0
- seaborn >= 0.11.0

Install all dependencies in one command:
```bash
pip install -r requirements.txt
```

## Future Improvements

- Hyperparameter tuning (Bayesian Optimization) to further improve model performance
- Integration of SHAP/LIME values for enhanced algorithmic explainability
- Cloud deployment (Docker, AWS ECS/GCP Cloud Run)
- Real-time fraud detection and anomaly scoring 