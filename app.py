import streamlit as st
import pandas as pd
import numpy as np
import shap
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from matplotlib import rcParams
import json
import os
import time
import tempfile
import shutil
import h5py

# region agent log
def _debug_log(hypothesis_id, message, data=None, run_id="run1"):
    try:
        payload = {
            "sessionId": "e4cbc6",
            "id": f"log_{int(time.time()*1000)}_{hypothesis_id}",
            "timestamp": int(time.time() * 1000),
            "location": "Streamlit_PTC0418/app.py",
            "message": message,
            "data": data or {},
            "runId": run_id,
            "hypothesisId": hypothesis_id,
        }
        os.makedirs("/Volumes/Wangyd/砥脊科技_数据/003李文鹿OSCC/.cursor", exist_ok=True)
        with open("/Volumes/Wangyd/砥脊科技_数据/003李文鹿OSCC/.cursor/debug-e4cbc6.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass
# endregion

# Configure matplotlib for better visualization
rcParams['font.family'] = 'sans-serif'
rcParams['font.size'] = 10

# Set page config with custom icon
st.set_page_config(
    page_title="Model prediction visualization",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
    <style>
    .main {background-color: #f8f9fa;}
    .stButton>button {background-color: #007bff; color: white; border-radius: 8px;}
    .stNumberInput>label {font-weight: bold; color: #2c3e50;}
    .sidebar .sidebar-content {background-color: #e9ecef;}
    h1 {color: #2c3e50; text-align: center;}
    h2 {color: #34495e; border-bottom: 2px solid #17a2b8; padding-bottom: 5px;}
    </style>
""", unsafe_allow_html=True)

# Title and introduction
st.title("PTC & Normal Model prediction visualization")
st.markdown("""
    This tool uses feature data to make predictions and provides mechanistic explanations through SHAP visualization.
    Adjust the feature value in the sidebar to observe the changes in the prediction results and SHAP values.
""")

# Load and prepare background data
@st.cache_data
def load_background_data():
    df = pd.read_excel('data/20feature_train.xlsx')
    # region agent log
    _debug_log("H1", "background data loaded", {"shape": list(df.shape), "columns": list(df.columns[:5])})
    # endregion
    return df.iloc[:, :-2]

# calc the cut_off
@st.cache_data
def calc_cut_off():
    df_y = pd.read_excel('data/20feature_test.xlsx').iloc[:, -1]
    df_pred_y = pd.read_excel('data/val_result.xlsx').iloc[:, -1]
    fpr, tpr, thresholds = roc_curve(df_y, df_pred_y)
    cut_off = thresholds[np.argmax(tpr - fpr)]
    return cut_off

# Load the pre-trained model
@st.cache_resource
def load_model():
    model_path = 'data/MODEL.h5'
    # region agent log
    _debug_log("H2", "load_model called", {"exists": os.path.exists(model_path), "tf_version": tf.__version__})
    # endregion
    try:
        return tf.keras.models.load_model(model_path, compile=False)
    except Exception as e:
        # region agent log
        _debug_log("H2", "standard load_model failed", {"error": str(e)[:500]})
        # endregion
        if "dtype" not in str(e):
            raise

        temp_dir = tempfile.mkdtemp()
        temp_path = os.path.join(temp_dir, 'patched_model.h5')
        shutil.copy2(model_path, temp_path)
        try:
            with h5py.File(temp_path, 'r+') as f:
                raw_config = f.attrs.get('model_config')
                if raw_config is None:
                    raise ValueError("model_config not found in h5 attrs")
                model_config = json.loads(raw_config.decode('utf-8') if isinstance(raw_config, bytes) else raw_config)
                if 'config' in model_config and 'layers' in model_config['config']:
                    for layer in model_config['config']['layers']:
                        layer_config = layer.get('config', {})
                        for init_key in ['kernel_initializer', 'bias_initializer']:
                            init_cfg = layer_config.get(init_key)
                            if isinstance(init_cfg, dict) and 'config' in init_cfg and 'dtype' in init_cfg['config']:
                                del init_cfg['config']['dtype']
                f.attrs['model_config'] = json.dumps(model_config).encode('utf-8')

            model = tf.keras.models.load_model(temp_path, compile=False)
            # region agent log
            _debug_log("H2", "patched h5 model loaded", {"input_shape": str(model.input_shape), "output_shape": str(model.output_shape)})
            # endregion
            return model
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

# Initialize data and model
background_data = load_background_data()
model = load_model()

# Default values for features
default_values = background_data.iloc[0, :].to_dict()

cut_off = calc_cut_off()

# Sidebar configuration
st.sidebar.header("Feature Inputs")
st.sidebar.markdown("Adjust values of features:")

# Reset button
if st.sidebar.button("Reset to Defaults", key="reset"):
    st.session_state.update(default_values)

features = list(default_values.keys())
values = {}
cols = st.sidebar.columns(2)

for i, feature in enumerate(features):
    with cols[i % 2]:
        values[feature] = st.number_input(
            feature,
            min_value=float(background_data[feature].min()),
            max_value=float(background_data[feature].max()),
            value=default_values[feature],
            step=0.001,
            format="%.3f",
            key=feature
        )

# Prepare input data
def prepare_input_data():
    return pd.DataFrame([values])

# Main analysis
@st.cache_data
def determine_model_type():
    try:
        # Read target variable
        df_y = pd.read_excel('data/20feature_test.xlsx').iloc[:, -1]
        
        # Determine variable type
        unique_values = df_y.nunique()
        
        # If number of unique values <= 2 or variable type is object/category, it's a classification model
        if unique_values <= 2 or df_y.dtype in ['object', 'category']:
            model_type = "classification"
            # Get class labels
            labels = df_y.unique()
            return model_type, labels
        else:
            model_type = "regression"
            return model_type, None
            
    except Exception as e:
        st.error(f"Error determining model type: {str(e)}")
        return None, None

# Add model type determination in main program
model_type, class_labels = determine_model_type()

if st.button("Analyze Calculation", key="calculate"):
    input_df = prepare_input_data()
    
    # Prediction
    prediction = model.predict(input_df.values, verbose=0)[0][0]
    with st.container():
        st.header("📈 Prediction Result")    
        col1, col2 = st.columns(2)
        with col1:
            if model_type == "classification":
                # Classification model display
                predicted_class = class_labels[1] if prediction >= cut_off else class_labels[0]
                st.metric(
                    "Probability", 
                    f"{prediction:.4f}", 
                    delta=f"Predicted Class: {predicted_class}",
                    delta_color="inverse"
                )
            else:
                # Regression model display
                st.metric(
                    "Predicted Value", 
                    f"{prediction:.4f}"
                )
        with col2:
            if model_type == "classification":
                st.metric(
                    "Classification Threshold", 
                    f"{cut_off:.4f}"
                )
            else:
                # Display statistical information for regression model
                st.metric(
                    "Prediction Range", 
                    f"{df_y.min():.2f} - {df_y.max():.2f}"
                )
    
    # SHAP explanation
    try:
        explainer = shap.DeepExplainer(model, background_data.values)
        shap_values = np.squeeze(np.array(explainer.shap_values(input_df.values)))
        expected_value = explainer.expected_value[0] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
        base_value = float(expected_value.numpy() if hasattr(expected_value, "numpy") else expected_value)
        explainer_name = "DeepExplainer"
    except Exception as e:
        # region agent log
        _debug_log("H3", "DeepExplainer failed, using KernelExplainer", {"error": str(e)[:500], "input_shape": list(input_df.shape)})
        # endregion
        background_summary = shap.kmeans(background_data.values, 10)
        explainer = shap.KernelExplainer(lambda x: model.predict(x, verbose=0), background_summary)
        shap_values_raw = explainer.shap_values(input_df.values)
        shap_values = np.squeeze(shap_values_raw[0] if isinstance(shap_values_raw, list) else shap_values_raw)
        expected_value = explainer.expected_value[0] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
        base_value = float(expected_value)
        explainer_name = "KernelExplainer"
    # region agent log
    _debug_log("H3", "SHAP values ready", {"explainer": explainer_name, "shap_shape": list(np.array(shap_values).shape), "base_value": float(base_value)})
    # endregion

    # Visualization tabs
    tab1, tab2, tab3 = st.tabs(["Force Plot", "Decision Plot", "Mechanistic Insights"])
    
    with tab1:
        st.subheader("Force Plot")
        with st.columns([3, 1])[0]:
            explanation = shap.Explanation(
                values=shap_values, 
                base_values=base_value, 
                feature_names=input_df.columns,
                data=input_df.values[0].round(3)
            )
            shap.plots.force(explanation, matplotlib=True, show=False, figsize=(20, 4))
            st.pyplot(plt.gcf(), clear_figure=True)

    with tab2:
        st.subheader("Decision Plot")
        with st.columns([2, 2])[0]:
            try:
                shap.decision_plot(
                    base_value,
                    np.array(shap_values).reshape(1, -1),
                    features=input_df.iloc[[0]],
                    feature_names=list(input_df.columns),
                    show=False,
                )
                st.pyplot(plt.gcf(), clear_figure=True)
                # region agent log
                _debug_log("H4", "decision plot rendered", {"feature_count": len(input_df.columns)})
                # endregion
            except Exception as e:
                # region agent log
                _debug_log("H4", "decision plot failed", {"error": str(e)[:500]})
                # endregion
                st.error(f"Decision Plot generation failed: {e}")
    
    with tab3:
        st.subheader("Mechanistic Insights")
        importance_df = pd.DataFrame({'Feature': input_df.columns, 'SHAP Value': shap_values})
        importance_df = importance_df.sort_values('SHAP Value', ascending=False)
        st.dataframe(importance_df.style.background_gradient(cmap='coolwarm', subset=['SHAP Value']))