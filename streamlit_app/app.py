"""
Software Defect Prediction - Streamlit Interface
XGBoost + SMOTE + MinMax  (matches the updated Colab with correlation-based feature selection)
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# Optional SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "jm1.csv"
MODEL_DIR = BASE_DIR / "saved_model"
MODEL_PATH = MODEL_DIR / "xgb_model.json"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.joblib"
METRICS_PATH = MODEL_DIR / "metrics.joblib"

# All possible JM1 metric keys (used only when the app has to train from scratch)
ALL_FEATURE_NAMES = [
    "loc", "v(g)", "ev(g)", "iv(g)", "n", "v", "l", "d", "i", "e", "b", "t",
    "lOCode", "lOComment", "lOBlank", "locCodeAndComment",
    "uniq_Op", "uniq_Opnd", "total_Op", "total_Opnd", "branchCount"
]

# Full display names shown in the UI
FEATURE_DISPLAY_NAMES = {
    "loc": "loc (Lines of Code)",
    "v(g)": "v(g) (Cyclomatic Complexity)",
    "ev(g)": "ev(g) (Essential Complexity)",
    "iv(g)": "iv(g) (Design Complexity)",
    "n": "n (Halstead Program Length)",
    "v": "v (Halstead Volume)",
    "l": "l (Halstead Program Level)",
    "d": "d (Halstead Difficulty)",
    "i": "i (Halstead Intelligence Content)",
    "e": "e (Halstead Effort)",
    "b": "b (Halstead Estimated Bugs)",
    "t": "t (Halstead Time Estimator)",
    "lOCode": "lOCode (Lines of Code - Code Lines)",
    "lOComment": "lOComment (Lines of Comments)",
    "lOBlank": "lOBlank (Blank Lines)",
    "locCodeAndComment": "locCodeAndComment (Lines Containing Code and Comments)",
    "uniq_Op": "uniq_Op (Number of Unique Operators)",
    "uniq_Opnd": "uniq_Opnd (Number of Unique Operands)",
    "total_Op": "total_Op (Total Number of Operators)",
    "total_Opnd": "total_Opnd (Total Number of Operands)",
    "branchCount": "branchCount (Branch Count)"
}

FEATURE_DESCRIPTIONS = {
    "loc": "McCabe line count of code",
    "v(g)": "Cyclomatic complexity – number of independent paths",
    "ev(g)": "Essential complexity – unstructured control-flow complexity",
    "iv(g)": "Design complexity associated with module interactions",
    "n": "Halstead total operators + operands",
    "v": "Halstead volume",
    "l": "Halstead program level",
    "d": "Halstead difficulty",
    "i": "Halstead intelligence content",
    "e": "Halstead effort",
    "b": "Halstead estimated number of bugs",
    "t": "Halstead time estimator",
    "lOCode": "Number of lines that contain code",
    "lOComment": "Number of comment lines",
    "lOBlank": "Number of blank lines",
    "locCodeAndComment": "Lines that contain both code and comments",
    "uniq_Op": "Number of distinct operators",
    "uniq_Opnd": "Number of distinct operands",
    "total_Op": "Total number of operators",
    "total_Opnd": "Total number of operands",
    "branchCount": "Number of branches in the control-flow graph",
}

DEFAULT_VALUES = {
    "loc": 20.0, "v(g)": 3.0, "ev(g)": 1.0, "iv(g)": 2.0,
    "n": 50.0, "v": 200.0, "l": 0.1, "d": 10.0, "i": 20.0,
    "e": 2000.0, "b": 0.07, "t": 111.0,
    "lOCode": 15, "lOComment": 2, "lOBlank": 3, "locCodeAndComment": 0,
    "uniq_Op": 10.0, "uniq_Opnd": 15.0, "total_Op": 30.0, "total_Opnd": 20.0,
    "branchCount": 5.0,
}

# Logical groups for the form (only features present in the model will appear)
FEATURE_GROUPS = {
    "Size & Complexity (McCabe)": ["loc", "v(g)", "ev(g)", "iv(g)", "branchCount"],
    "Halstead Metrics": ["n", "v", "l", "d", "i", "e", "b", "t"],
    "Lines of Code": ["lOCode", "lOComment", "lOBlank", "locCodeAndComment"],
    "Operators & Operands": ["uniq_Op", "uniq_Opnd", "total_Op", "total_Opnd"],
}


# ---------- Load saved Colab artifacts ----------
@st.cache_resource(show_spinner="Loading trained XGBoost model...")
def get_model_artifacts():
    required = [MODEL_PATH, SCALER_PATH, FEATURE_NAMES_PATH]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        st.error("Missing trained model files: " + ", ".join(missing))
        st.info("Export the model, scaler, and selected feature names from the same Colab training run.")
        st.stop()

    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))
    scaler = joblib.load(SCALER_PATH)
    feature_cols = list(joblib.load(FEATURE_NAMES_PATH))
    metrics = joblib.load(METRICS_PATH) if METRICS_PATH.exists() else {}
    key_map = {
        "Accuracy": "accuracy", "Precision": "precision", "Recall": "recall",
        "F1 Score": "f1", "ROC-AUC": "roc_auc",
    }
    metrics = {key_map.get(str(k), str(k).lower()): v for k, v in metrics.items()}

    if len(feature_cols) != model.n_features_in_:
        st.error(f"Model expects {model.n_features_in_} features but feature_names.joblib contains {len(feature_cols)}.")
        st.stop()
    if len(set(feature_cols)) != len(feature_cols):
        st.error("Duplicate feature names found in feature_names.joblib.")
        st.stop()

    model_names = model.get_booster().feature_names
    if model_names is not None and model_names != feature_cols:
        # XGBoost may have generic f0, f1... names when fitted on an array.
        generic = [f"f{i}" for i in range(len(feature_cols))]
        if model_names != generic:
            st.error("Model feature order does not match feature_names.joblib. Re-export from the same Colab run.")
            st.stop()
    return model, scaler, feature_cols, metrics


def scale_selected_features(row: pd.DataFrame, scaler, feature_cols):
    """Apply the ORIGINAL MinMaxScaler transformation to selected columns.

    Supports either a scaler fitted on the selected 15 features or a scaler
    fitted on all 21 features before the correlation-based feature selection.
    Does not refit the scaler or invent values for omitted features.
    """
    n_scaler = int(scaler.n_features_in_)
    n_selected = len(feature_cols)

    if hasattr(scaler, "feature_names_in_"):
        scaler_features = list(scaler.feature_names_in_)
    elif n_scaler == len(ALL_FEATURE_NAMES):
        # Only valid when Colab fitted the scaler in the original dataset order.
        # A scaler fitted to a NumPy array does not store column names.
        scaler_features = list(ALL_FEATURE_NAMES)
        st.warning("Scaler has no saved column names. Assuming the original 21-feature JM1 order. Verify this matches Colab.")
    elif n_scaler == n_selected:
        scaler_features = list(feature_cols)
    else:
        raise ValueError(
            f"Scaler has {n_scaler} features and no feature names; cannot safely "
            f"map it to the {n_selected} model features. Re-export scaler metadata from Colab."
        )

    missing = [f for f in feature_cols if f not in scaler_features]
    if missing:
        raise ValueError(f"Selected features absent from scaler: {missing}")

    if n_scaler == n_selected and scaler_features == feature_cols:
        return scaler.transform(row[feature_cols])

    # MinMaxScaler transforms each feature independently:
    # X_scaled[:, j] = X[:, j] * scale_[j] + min_[j].
    # Hence we can select the original fitted coefficients for our 15 features.
    indices = [scaler_features.index(f) for f in feature_cols]
    values = row[feature_cols].to_numpy(dtype=float)
    result = values * np.asarray(scaler.scale_)[indices] + np.asarray(scaler.min_)[indices]
    if getattr(scaler, "clip", False):
        lo, hi = scaler.feature_range
        result = np.clip(result, lo, hi)
    return result


# ---------- UI ----------
def inject_css():
    st.markdown("""
    <style>
    .pred-defective {
        background: #fed7d7; border-left: 6px solid #e53e3e;
        padding: 1.2rem 1.5rem; border-radius: 8px; margin: 1rem 0;
    }
    .pred-clean {
        background: #c6f6d5; border-left: 6px solid #38a169;
        padding: 1.2rem 1.5rem; border-radius: 8px; margin: 1rem 0;
    }
    .stButton > button {
        width: 100%; background-color: #2b6cb0; color: white;
        font-weight: 600; border-radius: 8px;
    }
    </style>
    """, unsafe_allow_html=True)


def page_predict(model, scaler, feature_cols):
    st.title("Software Defect Prediction")
    st.write(
        "Enter the static code metrics below. "
        "Only the features selected by the correlation-based procedure in the Colab notebook are shown. "
        "Model = XGBoost + SMOTE + Min-Max scaling."
    )

    input_values = {}
    # Show only groups that contain at least one selected feature
    for group_name, cols in FEATURE_GROUPS.items():
        present = [f for f in cols if f in feature_cols]
        if not present:
            continue
        with st.expander(group_name, expanded=(group_name.startswith("Size"))):
            ui_cols = st.columns(2)
            for i, feat in enumerate(present):
                with ui_cols[i % 2]:
                    display_name = FEATURE_DISPLAY_NAMES.get(feat, feat)
                    input_values[feat] = st.number_input(
                        display_name,
                        value=float(DEFAULT_VALUES.get(feat, 0.0)),
                        min_value=0.0,
                        step=0.1,
                        help=FEATURE_DESCRIPTIONS.get(feat, f"Internal key: {feat}"),
                        key=f"inp_{feat}"
                    )

    # Safety: any selected feature that was not placed in a group
    for feat in feature_cols:
        if feat not in input_values:
            display_name = FEATURE_DISPLAY_NAMES.get(feat, feat)
            input_values[feat] = st.number_input(
                display_name,
                value=float(DEFAULT_VALUES.get(feat, 0.0)),
                min_value=0.0,
                step=0.1,
                help=FEATURE_DESCRIPTIONS.get(feat, f"Internal key: {feat}"),
                key=f"inp_{feat}"
            )

    if st.button("Predict Defect", type="primary"):
        # Order must match the order used when the model was trained
        row = pd.DataFrame([{f: input_values[f] for f in feature_cols}], columns=feature_cols)
        try:
            row_scaled = scale_selected_features(row, scaler, feature_cols)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        
        
        
        proba = model.predict_proba(row_scaled)[0]
        defect_prob = float(proba[1])
        threshold = 0.50
        pred = int(defect_prob >= threshold)
        st.write(f"Non-Defective Probability: {proba[0]*100:.2f}%")
        st.write(f"Defective Probability: {proba[1]*100:.2f}%")
        st.write(f"Prediction Threshold: {threshold}")
        
        st.markdown("---")
        if pred == 1:
            st.markdown(f"""
            <div class="pred-defective">
                <h3 style="margin:0;color:#9b2c2c;">⚠ Defective Module Predicted</h3>
                <p>Probability of defect: <strong>{defect_prob*100:.2f}%</strong></p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="pred-clean">
                <h3 style="margin:0;color:#276749;">✓ Non-Defective Module Predicted</h3>
                <p>Probability of defect: <strong>{defect_prob*100:.2f}%</strong></p>
            </div>
            """, unsafe_allow_html=True)

        st.subheader("Top Feature Importances")
        imp_df = (pd.DataFrame({
            "Feature": [FEATURE_DISPLAY_NAMES.get(f, f) for f in feature_cols],
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False).head(10))
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=imp_df, x="Importance", y="Feature", ax=ax, color="steelblue")
        st.pyplot(fig)
        plt.close()

        if SHAP_AVAILABLE:
            with st.expander("SHAP Local Explanation"):
                try:
                    explainer = shap.TreeExplainer(model)
                    shap_vals = explainer.shap_values(row_scaled)
                    shap_df = pd.DataFrame({
                        "Feature": [FEATURE_DISPLAY_NAMES.get(f, f) for f in feature_cols],
                        "Value": row.iloc[0].to_numpy(),
                        "SHAP": shap_vals[0]
                    }).sort_values("SHAP", key=abs, ascending=False)
                    st.dataframe(shap_df.head(12), use_container_width=True)
                except Exception as e:
                    st.warning(str(e))


def page_model_info(metrics, feature_cols):
    st.title("Model Performance")
    m1, m2, m3, m4, m5 = st.columns(5)
    for col, key, title in zip(
        [m1, m2, m3, m4, m5],
        ["accuracy", "precision", "recall", "f1", "roc_auc"],
        ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
    ):
        val = metrics.get(key)
        col.metric(title, f"{float(val)*100:.2f}%" if val is not None else "Not saved")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Confusion Matrix")
        cm_data = metrics.get("confusion_matrix")
        if cm_data is None:
            st.info("Confusion matrix was not included in metrics.joblib.")
        else:
            cm = np.array(cm_data)
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["Non-Defective", "Defective"],
                        yticklabels=["Non-Defective", "Defective"], ax=ax)
            st.pyplot(fig)
            plt.close(fig)
    with col2:
        st.subheader("ROC Curve")
        if "y_test" not in metrics or "y_prob" not in metrics:
            st.info("ROC curve data was not included in metrics.joblib.")
        else:
            fpr, tpr, _ = roc_curve(np.array(metrics["y_test"]), np.array(metrics["y_prob"]))
            fig, ax = plt.subplots(figsize=(5, 4))
            auc_label = f"AUC = {float(metrics['roc_auc']):.4f}" if "roc_auc" in metrics else "ROC curve"
            ax.plot(fpr, tpr, label=auc_label)
            ax.plot([0, 1], [0, 1], "--", color="gray")
            ax.legend()
            ax.grid(alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)

    st.subheader("Feature Importance")
    if "feature_importances" not in metrics or len(metrics["feature_importances"]) != len(feature_cols):
        st.info("Feature importance values were not included in metrics.joblib.")
    else:
        imp_df = (pd.DataFrame({
            "Feature": [FEATURE_DISPLAY_NAMES.get(f, f) for f in feature_cols],
            "Importance": metrics["feature_importances"]
        }).sort_values("Importance", ascending=False))
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.barplot(data=imp_df.head(15), x="Importance", y="Feature", ax=ax, color="steelblue")
        st.pyplot(fig)
        plt.close(fig)


def page_about():
    st.title("About")
    st.markdown("""
    This app implements the explainable defect-prediction pipeline described in the case study:

    1. NASA **JM1** dataset  
    2. Correlation-based feature selection (mandatory metrics + ranked candidates, redundancy filter)  
    3. Min-Max scaling (original scaler coefficients preserved)  
    4. **SMOTE** for class imbalance  
    5. **XGBoost** classifier  
    6. Optional **SHAP** explanations  

    Only the features retained by the Colab feature-selection step are shown in the prediction form.
    Full metric names are displayed for clarity.

    **How to run**
    """)
    st.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")
    st.markdown(
        "Put `jm1.csv` next to `app.py`.  \n"
        "Copy the `saved_model/` folder from the same Colab training run into this project."
    )


def main():
    st.set_page_config(
        page_title="Software Defect Prediction",
        page_icon="🐞",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    model, scaler, feature_cols, metrics = get_model_artifacts()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Predict", "Model Performance", "About"],
        index=0,
    )

    # Show which features the loaded model actually uses
    with st.sidebar.expander("Selected features (from model)"):
        for f in feature_cols:
            st.write(f"• {FEATURE_DISPLAY_NAMES.get(f, f)}")

    if page == "Predict":
        page_predict(model, scaler, feature_cols)
    elif page == "Model Performance":
        page_model_info(metrics, feature_cols)
    else:
        page_about()


if __name__ == "__main__":
    main()