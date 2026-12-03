# Software Defect Prediction Using XGBoost and Explainable AI

An MSc Computer Science case study on predicting defective software modules using static software metrics, machine learning and explainable artificial intelligence (XAI).

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![Streamlit](https://img.shields.io/badge/Application-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![XAI](https://img.shields.io/badge/XAI-SHAP%20%7C%20LIME-blue)

## Project Overview

Software defect prediction aims to identify potentially defective software modules before deployment, helping developers prioritise testing and quality assurance. This project investigates XGBoost for binary defect classification and compares its performance with Decision Tree and Random Forest classifiers. SHAP and LIME are used to interpret model predictions, and a Streamlit application provides an interactive prediction interface.

## Objectives

- Predict defective and non-defective software modules using static code metrics.
- Address class imbalance using SMOTE on training data.
- Reduce feature redundancy through correlation-based feature selection.
- Compare XGBoost with Decision Tree and Random Forest.
- Interpret model behaviour using SHAP and LIME.
- Provide an interactive software defect prediction application.

## Dataset

The project uses the JM1 software defect dataset. The target variable is `defects`, encoded as 0 (non-defective) and 1 (defective). Input variables include software size, complexity and Halstead metrics.

| Metric | Description |
| --- | --- |
| `loc` | Lines of code |
| `v(g)` | Cyclomatic complexity |
| `iv(g)` | Design complexity |
| `ev(g)` | Essential complexity |
| `n` | Halstead program length |
| `v` | Halstead volume |
| `branchCount` | Branch count |

The project uses 15 selected features, retaining `loc`, `v(g)` and `iv(g)`.

The dataset is not distributed with this repository. Obtain JM1 separately from an authorised source and configure the notebook to use its local path.

## Methodology

```mermaid
flowchart TD
    A[JM1 Dataset] --> B[Data Preparation and Stratified 80/20 Split]
    B --> C[Training Data]
    B --> D[Held-out Test Data]
    C --> E[Median Imputation and Min-Max Scaling]
    E --> F[Correlation-based Feature Selection]
    F --> G[SMOTE on Training Data]
    G --> H[Model Training]
    H --> I[XGBoost / Decision Tree / Random Forest]
    D --> J[Apply Fitted Preprocessing and Selected Features]
    J --> K[Model Evaluation]
    I --> K
    C --> L[Five-fold Stratified Cross-validation]
    K --> M[SHAP and LIME Explanations]
    I --> N[Streamlit Prediction Application]
```

The diagram is a conceptual overview. The notebook is the authoritative source for the exact implementation and ordering of preprocessing operations.

## Model Evaluation

The models are evaluated using accuracy, precision, recall, F1-score and ROC-AUC. Accuracy is the primary comparison metric in this case study; minority-class recall and ROC-AUC provide additional context because the dataset is imbalanced.

Reported case study comparison (percent):

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 79.33 | 45.12 | 31.83 | 37.33 | 72.62 |
| Decision Tree | 72.39 | 34.85 | 49.17 | 40.79 | 66.83 |
| Random Forest | 78.59 | 43.90 | 38.48 | 41.01 | 73.71 |

XGBoost achieved the highest reported accuracy among the compared models, while Random Forest achieved the highest reported ROC-AUC. The reported results should be checked against the final notebook before publication; accuracy alone does not establish superiority on an imbalanced dataset.

## Explainable AI

- **SHAP:** Provides global feature importance and local contributions to individual predictions.
- **LIME:** Approximates the model locally to explain individual software module predictions.

These explanations describe model behaviour rather than causal relationships.

## Streamlit Application

The application accepts software metrics and predicts whether a module is defective or non-defective using the saved XGBoost model and its preprocessing artifacts. Prediction quality depends on the input metrics and the training data.

## Repository Structure

```text
software-defect-prediction/
├── notebooks/         # Model development notebook
├── results/           # Evaluation plots
├── screenshots/       # Application screenshots
├── streamlit_app/
│   ├── saved_model/   # Model and preprocessing artifacts
│   ├── app.py         # Streamlit application
│   └── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

Clone this repository using the URL available under the GitHub **Code** button, then open the cloned folder in a terminal. On Windows, run:

```powershell
cd streamlit_app
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal. Keep the saved model files in their existing locations. If `app.py` reads JM1 at runtime, obtain the dataset separately and place it at the path expected by the application. The dataset and academic report are intentionally excluded from this repository. Only load trusted serialized model artifacts.

## Technologies Used

Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, Matplotlib, Seaborn, SHAP, LIME, Streamlit and Google Colab.

## Limitations and Future Work

- Class imbalance and limited minority-class detection performance.
- Correlation-based feature selection primarily captures linear relationships.
- Further validation using additional datasets and cross-project testing.
- Fit all preprocessing and feature selection within cross-validation folds to reduce leakage risk.
- Investigate threshold optimisation, calibration and deep learning approaches.
- Extend the application with richer prediction explanations and validation.

## References

- T. Chen and C. Guestrin, “XGBoost: A Scalable Tree Boosting System,” KDD, 2016. https://doi.org/10.1145/2939672.2939785
- S. M. Lundberg and S.-I. Lee, “A Unified Approach to Interpreting Model Predictions,” NeurIPS, 2017.
- M. T. Ribeiro, S. Singh and C. Guestrin, “Why Should I Trust You?: Explaining the Predictions of Any Classifier,” KDD, 2016. https://doi.org/10.1145/2939672.2939778

## Academic Context

Developed as an MSc Computer Science academic case study. This repository is intended for research, learning and demonstration purposes.
