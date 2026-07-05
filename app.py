import os
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import xgboost as xgb
from src.recommendations import get_career_details

# Page configuration (kept exactly as original)
st.set_page_config(
    page_title="Career Path Prediction and Guidance System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom injected CSS styling to precisely replicate the target screenshot's frontend look & feel
st.markdown("""
<style>
    /* Global Styles */
    .stApp {
        background-color: #0B0E14; /* Match dark theme background */
        font-family: 'Inter', sans-serif;
        color: #E2E8F0;
    }
    
    /* Top Banner Header */
    .dashboard-header-title {
        color: #F8FAFC;
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        font-size: 2.2rem;
        text-align: center;
        margin-bottom: 2px;
        letter-spacing: -0.5px;
    }
    
    .dashboard-header-subtitle {
        color: #8B949E;
        font-size: 0.95rem;
        text-align: center;
        margin-bottom: 25px;
    }
    
    /* Card/Container styling */
    .glass-card {
        background-color: #161B22 !important; /* GitHub dark panel color */
        border: 1px solid #30363D !important; /* Thin gray border */
        border-radius: 8px !important;
        padding: 24px !important;
        margin-bottom: 24px !important;
    }
    
    /* Slider overrides - change track to blue/gray */
    div[data-baseweb="slider"] > div > div {
        background: #21262D !important;
    }
    div[data-baseweb="slider"] > div > div > div {
        background: #1F6FEB !important; /* Selected progress track color */
    }
    div[data-baseweb="slider"] button {
        background-color: #58A6FF !important; /* Slider handle thumb */
        border: 2px solid #1F6FEB !important;
    }
    
    /* Career Prediction Result Box (blue outline style from screenshot) */
    .result-box {
        background: linear-gradient(135deg, rgba(31, 119, 180, 0.12) 0%, rgba(31, 119, 180, 0.04) 100%);
        border: 1px solid rgba(56, 139, 253, 0.4);
        border-radius: 8px;
        padding: 24px;
        margin-top: 15px;
        margin-bottom: 25px;
        text-align: center;
    }
    
    .result-role {
        font-family: 'Outfit', sans-serif;
        color: #58A6FF;
        font-size: 2.0rem;
        font-weight: 800;
        margin-bottom: 6px;
    }
    
    .result-track {
        background-color: rgba(31, 119, 180, 0.2);
        color: #58A6FF;
        border: 1px solid rgba(31, 119, 180, 0.3);
        border-radius: 12px;
        padding: 4px 12px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
    }
    
    /* Lists styling */
    .custom-list-item {
        display: flex;
        align-items: flex-start;
        margin-bottom: 12px;
        color: #C9D1D9;
        line-height: 1.5;
        font-size: 0.88rem;
    }
    
    .custom-list-icon {
        margin-right: 12px;
        margin-top: 3px;
        color: #58A6FF;
        font-size: 1.1rem;
    }
    
    .course-badge {
        background-color: rgba(56, 139, 253, 0.08);
        border: 1px solid rgba(56, 139, 253, 0.18);
        color: #E2E8F0;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 10px;
        display: block;
        font-size: 0.85rem;
        font-weight: 500;
        width: 100%;
        transition: all 0.3s ease;
    }
    
    .course-badge:hover {
        background-color: rgba(56, 139, 253, 0.15);
        border-color: #58A6FF;
        transform: translateY(-2px);
    }
    
    /* Make native progress bars blue */
    div[data-testid="stProgress"] > div > div > div > div {
        background-color: #1F6FEB !important;
    }
    
    /* Blue prediction button */
    .stButton>button {
        background-color: #1F6FEB !important;
        border: 1px solid #388BFD !important;
        color: white !important;
        font-weight: 600;
        border-radius: 6px;
        padding: 8px 16px;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 6px;
        width: 100%;
    }
    
    .stButton>button:hover {
        background-color: #388BFD !important;
        border-color: #58A6FF !important;
    }
    
    /* Table styling for performance analytics */
    .metric-table {
        width: 100%;
        border-collapse: collapse;
        margin: 15px 0;
    }
    
    .metric-table th {
        background-color: #161B22;
        color: #8B949E;
        font-weight: 600;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        padding: 12px 14px;
        border-bottom: 1px solid #30363D;
        text-align: left;
    }
    
    .metric-table td {
        padding: 12px 14px;
        border-bottom: 1px solid #30363D;
        color: #E2E8F0;
        font-size: 0.88rem;
    }
    
    /* Footer styles */
    .footer {
        text-align: center;
        margin-top: 4rem;
        color: #8B949E;
        font-size: 0.85rem;
        border-top: 1px solid #30363D;
        padding-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Project paths
PROJECT_DIR = r"D:\career-guidance-system"
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
STATIC_DIR = os.path.join(PROJECT_DIR, "static")

# Helper to load preprocessor
@st.cache_resource
def load_preprocessor():
    path = os.path.join(MODELS_DIR, "preprocessor.pkl")
    return joblib.load(path)

# Helper to load models
@st.cache_resource
def load_model(model_name):
    if model_name == "Deep Learning (Neural Network)":
        path = os.path.join(MODELS_DIR, "dl_model.pkl")
        return joblib.load(path)
    elif model_name == "XGBoost":
        path = os.path.join(MODELS_DIR, "xgb_model.json")
        model = xgb.XGBClassifier()
        model.load_model(path)
        return model
    elif model_name == "LightGBM":
        path = os.path.join(MODELS_DIR, "lgb_model.pkl")
        return joblib.load(path)
    elif model_name == "CatBoost":
        import catboost as cb
        path = os.path.join(MODELS_DIR, "catboost_model.cbm")
        model = cb.CatBoostClassifier()
        model.load_model(path)
        return model
    return None

try:
    preprocessor = load_preprocessor()
except Exception as e:
    st.error(f"Error loading preprocessor: {e}. Please ensure data preprocessing has been run.")
    st.stop()

# Extract nominal categories
nominal_cols = preprocessor['nominal_cols']
ohe_categories = preprocessor['ohe'].categories_
categories_map = {col: list(cats) for col, cats in zip(nominal_cols, ohe_categories)}

# Sidebar content (exactly original structure)
st.sidebar.markdown("<h2 style='text-align: center; color: #F8FAFC;'>⚙️ Configuration</h2>", unsafe_allow_html=True)

# Model Selector (exactly original structure)
selected_model_name = st.sidebar.selectbox(
    "Choose Prediction Model",
    ["XGBoost", "Deep Learning (Neural Network)", "LightGBM", "CatBoost"]
)

# Navigation Selector (exactly original structure)
page_mode = st.sidebar.radio(
    "Go To Page",
    ["🔮 Career Prediction", "📊 Dashboard & Performance"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='padding: 15px; border-radius: 10px; background-color: #161B22; border: 1px solid #30363D;'>
    <h4 style='color:#58A6FF;margin-top:0;'>💡 Information</h4>
    <p style='font-size:0.85rem;color:#8B949E;line-height:1.4;'>
        This system evaluates student academic results, skills, and personal interests to suggest an optimal professional career path.
    </p>
</div>
""", unsafe_allow_html=True)

# Load the selected model
try:
    model = load_model(selected_model_name)
except Exception as e:
    st.sidebar.error(f"Error loading model: {e}")
    model = None

# MAIN PAGE CONTENT
if page_mode == "🔮 Career Prediction":
    st.markdown("<div class='dashboard-header-title'>Career Path Prediction and Guidance System</div>", unsafe_allow_html=True)
    st.markdown("<div class='dashboard-header-subtitle'>Student skill mapping and career path planning advisory panel</div>", unsafe_allow_html=True)
    st.divider()
    
    st.markdown("<h3 style='margin-bottom:20px; font-family:Outfit; color: #F8FAFC;'>📝 Student Profile Input Form</h3>", unsafe_allow_html=True)
    
    # Form layout inside glass card (exactly original code structure)
    with st.form("student_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("<h4 style='color: #58A6FF; border-bottom: 1px solid #30363D; padding-bottom: 5px;'>📊 Academic & Tech Scores</h4>", unsafe_allow_html=True)
            logical = st.slider("Logical Quotient Rating", 1, 9, 5, help="Rating of student's logical reasoning skills (1-9)")
            coding = st.slider("Coding Skills Rating", 1, 9, 5, help="Rating of student's coding capabilities (1-9)")
            hackathons = st.slider("Hackathons Attended", 0, 6, 2, help="Number of hackathons attended (0-6)")
            public_speaking = st.slider("Public Speaking Points", 1, 9, 5, help="Rating of public speaking skills (1-9)")
            
            st.markdown("<h4 style='color: #58A6FF; border-bottom: 1px solid #30363D; padding-bottom: 5px; margin-top:20px;'>🗣️ Personality & Habits</h4>", unsafe_allow_html=True)
            self_learning = st.selectbox("Self-learning Capability?", ["yes", "no"])
            introvert = st.selectbox("Is Introvert?", ["yes", "no"])
            team_work = st.selectbox("Worked in Teams Ever?", ["yes", "no"])
            work_style = st.selectbox("Worker Style", ["smart worker", "hard worker"])
            
        with col2:
            st.markdown("<h4 style='color: #58A6FF; border-bottom: 1px solid #30363D; padding-bottom: 5px;'>🎓 Certifications & Courses</h4>", unsafe_allow_html=True)
            cert = st.selectbox("Major Certification", categories_map['certifications'])
            workshop = st.selectbox("Major Workshop Attended", categories_map['workshops'])
            extra_courses = st.selectbox("Completed Extra Courses?", ["yes", "no"])
            reading_writing = st.selectbox("Reading and Writing Skills", ["poor", "medium", "excellent"])
            memory_score = st.selectbox("Memory Capability Score", ["poor", "medium", "excellent"])
            
        with col3:
            st.markdown("<h4 style='color: #58A6FF; border-bottom: 1px solid #30363D; padding-bottom: 5px;'>❤️ Interests & Ambitions</h4>", unsafe_allow_html=True)
            subject = st.selectbox("Most Interested Subject", categories_map['Interested subjects'])
            career_area = st.selectbox("Interested Career Area", categories_map['interested career area'])
            company_type = st.selectbox("Preferred Company Type", categories_map['Type of company want to settle in?'])
            book_type = st.selectbox("Interested Type of Books", categories_map['Interested Type of Books'])
            role_type = st.selectbox("Management or Technical Direction", ["Management", "Technical"])
            senior_input = st.selectbox("Taken Inputs from Seniors?", ["yes", "no"])
            
        submit_btn = st.form_submit_button("Predict Career Path 🚀", use_container_width=True)

    # Prediction Action (exactly original code structure)
    if submit_btn:
        if model is None:
            st.error("Model is not loaded. Please check model configurations.")
        else:
            with st.spinner("Analyzing student profile and running model inference..."):
                # Assemble input row
                input_data = pd.DataFrame([{
                    'Logical quotient rating': logical,
                    'hackathons': hackathons,
                    'coding skills rating': coding,
                    'public speaking points': public_speaking,
                    'self-learning capability?': self_learning,
                    'Extra-courses did': extra_courses,
                    'certifications': cert,
                    'workshops': workshop,
                    'reading and writing skills': reading_writing,
                    'memory capability score': memory_score,
                    'Interested subjects': subject,
                    'interested career area': career_area,
                    'Type of company want to settle in?': company_type,
                    'Taken inputs from seniors or elders': senior_input,
                    'Interested Type of Books': book_type,
                    'Management or Technical': role_type,
                    'hard/smart worker': work_style,
                    'worked in teams ever?': team_work,
                    'Introvert': introvert
                }])
                
                # Apply preprocessor maps & preprocessing
                bin_map = preprocessor['binary_yes_no_map']
                for col in ['self-learning capability?', 'Extra-courses did', 'Taken inputs from seniors or elders', 'worked in teams ever?', 'Introvert']:
                    input_data[col] = input_data[col].map(bin_map)
                    
                input_data['Management or Technical'] = input_data['Management or Technical'].map(preprocessor['management_technical_map'])
                input_data['hard/smart worker'] = input_data['hard/smart worker'].map(preprocessor['hard_smart_map'])
                
                skill_map = preprocessor['skill_level_map']
                input_data['reading and writing skills'] = input_data['reading and writing skills'].map(skill_map)
                input_data['memory capability score'] = input_data['memory capability score'].map(skill_map)
                
                # Compute engineered features
                reading_val = input_data['reading and writing skills'].values[0]
                input_data['TechScore'] = (coding + logical) / 2.0
                input_data['InterpersonalScore'] = (public_speaking + reading_val) / 2.0
                
                # Extract preprocessed parts
                nominal_cols = preprocessor['nominal_cols']
                scale_cols = preprocessor['scale_cols']
                other_cols = preprocessor['other_cols']
                
                # Preprocess nominal features
                X_nom = preprocessor['ohe'].transform(input_data[nominal_cols])
                X_scaled = preprocessor['scaler'].transform(input_data[scale_cols])
                X_other = input_data[other_cols].values
                
                # Combine
                X_proc = np.hstack((X_scaled, X_other, X_nom))
                
                # Run prediction
                pred_class = model.predict(X_proc)[0]
                
                # Map prediction class back to string
                predicted_role = preprocessor['le'].inverse_transform([pred_class])[0]
                
                # Get recommendations
                rec = get_career_details(predicted_role)
                
                # Render results using screenshot-styled visual containers
                st.markdown("<h3 style='margin-top:40px; font-family:Outfit; color: #F8FAFC;'>🎯 Recommendation & Analysis</h3>", unsafe_allow_html=True)
                
                st.markdown(f"""
                <div class='result-box'>
                    <div style='font-size: 0.72rem; text-transform: uppercase; letter-spacing: 1.5px; color: #8B949E; font-weight: 700; margin-bottom: 6px;'>RECOMMENDED CAREER PATH</div>
                    <div class='result-role'>{rec['role']}</div>
                    <div class='result-track'>Track: {rec['track']}</div>
                </div>
                """, unsafe_allow_html=True)
                
                col_rec1, col_rec2 = st.columns(2)
                
                with col_rec1:
                    st.markdown("""
                    <div class='glass-card' style='height: 100%;'>
                        <h4 style='color: #58A6FF; margin-bottom: 20px;'>📚 Recommended Courses</h4>
                    """, unsafe_allow_html=True)
                    for course in rec['courses']:
                        st.markdown(f"<div class='course-badge'>✔️ {course}</div>", unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                with col_rec2:
                    st.markdown("""
                    <div class='glass-card' style='height: 100%;'>
                        <h4 style='color: #58A6FF; margin-bottom: 20px;'>📋 Action Plan to Realize Occupational Dreams</h4>
                    """, unsafe_allow_html=True)
                    for i, step in enumerate(rec['action_plan'], 1):
                        st.markdown(f"""
                        <div class='custom-list-item'>
                            <span class='custom-list-icon'>✔️</span>
                            <div><strong>Step {i}:</strong> {step}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)

# DASHBOARD PAGE CONTENT (exactly original structure)
elif page_mode == "📊 Dashboard & Performance":
    st.markdown("<div class='dashboard-header-title'>Dashboard & Performance Analysis</div>", unsafe_allow_html=True)
    st.markdown("<div class='dashboard-header-subtitle'>Evaluation metrics comparing models, and Exploratory Data Analysis findings.</div>", unsafe_allow_html=True)
    st.divider()
    
    tab_metrics, tab_eda = st.tabs(["📈 Model Evaluation", "🔍 Exploratory Data Analysis"])
    
    with tab_metrics:
        st.markdown("<h3 style='font-family:Outfit; color: #F8FAFC; margin-bottom: 15px;'>Model Metrics Comparison</h3>", unsafe_allow_html=True)
        
        # Load JSON evaluation results
        results_path = os.path.join(MODELS_DIR, "evaluation_results.json")
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                eval_results = json.load(f)
                
            # Create a comparison table
            comparison_data = []
            for m_name, metrics in eval_results.items():
                comparison_data.append({
                    "Model": m_name,
                    "Accuracy": f"{metrics['accuracy']*100:.2f}%",
                    "Precision (Weighted)": f"{metrics['precision']*100:.2f}%",
                    "Recall (Weighted)": f"{metrics['recall']*100:.2f}%",
                    "F1 Score (Weighted)": f"{metrics['f1']*100:.2f}%"
                })
            df_comp = pd.DataFrame(comparison_data)
            
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            # Styled html table
            table_html = """
            <table class="metric-table">
                <thead>
                    <tr>
                        <th>Algorithm Engine</th>
                        <th>Classification Accuracy</th>
                        <th>Weighted Precision</th>
                        <th>Weighted Recall</th>
                        <th>Weighted F1-Score</th>
                    </tr>
                </thead>
                <tbody>
            """
            for row in comparison_data:
                table_html += f"""
                    <tr>
                        <td style="font-weight: 600; color: #F1F5F9;">{row['Model']}</td>
                        <td style="font-family: Outfit; font-weight:700; color: #34D399;">{row['Accuracy']}</td>
                        <td>{row['Precision (Weighted)']}</td>
                        <td>{row['Recall (Weighted)']}</td>
                        <td>{row['F1 Score (Weighted)']}</td>
                    </tr>
                """
            table_html += "</tbody></table>"
            st.markdown(table_html, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Neural network training details
            if 'Deep Learning (Neural Network)' in eval_results:
                st.markdown("<h3 style='font-family:Outfit; color: #F8FAFC; margin-top: 30px; margin-bottom: 15px;'>Neural Network Validation Curves</h3>", unsafe_allow_html=True)
                col_curve1, col_curve2 = st.columns(2)
                
                history = eval_results['Deep Learning (Neural Network)']['history']
                
                with col_curve1:
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.markdown("<h4 style='color:#58A6FF; margin-top:0;'>Loss Curve</h4>", unsafe_allow_html=True)
                    st.line_chart(history['loss'])
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                with col_curve2:
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.markdown("<h4 style='color:#58A6FF; margin-top:0;'>Validation Accuracy Curve</h4>", unsafe_allow_html=True)
                    st.line_chart(history['val_accuracy'])
                    st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.warning("Evaluation results file not found. Please ensure model training has been successfully executed.")
            
    with tab_eda:
        st.markdown("<h3 style='font-family:Outfit; color: #F8FAFC; margin-bottom: 20px;'>Exploratory Data Analysis Plots</h3>", unsafe_allow_html=True)
        
        col_img1, col_img2 = st.columns(2)
        
        with col_img1:
            st.markdown("<div class='glass-card' style='text-align:center;'>", unsafe_allow_html=True)
            st.markdown("<h4 style='color:#F8FAFC; margin-top:0; margin-bottom:12px;'>Job Role Balance</h4>", unsafe_allow_html=True)
            img_path_1 = os.path.join(STATIC_DIR, "job_role_distribution.png")
            if os.path.exists(img_path_1):
                st.image(img_path_1, use_container_width=True)
            else:
                st.info("Visualizations not found. Run eda.py script first.")
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_img2:
            st.markdown("<div class='glass-card' style='text-align:center;'>", unsafe_allow_html=True)
            st.markdown("<h4 style='color:#F8FAFC; margin-top:0; margin-bottom:12px;'>Feature Correlation Heatmap</h4>", unsafe_allow_html=True)
            img_path_2 = os.path.join(STATIC_DIR, "correlation_matrix.png")
            if os.path.exists(img_path_2):
                st.image(img_path_2, use_container_width=True)
            else:
                st.info("Visualizations not found. Run eda.py script first.")
            st.markdown("</div>", unsafe_allow_html=True)
            
        # Display the scatter plot
        st.markdown("<div class='glass-card' style='text-align:center;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#F8FAFC; margin-top:0; margin-bottom:12px;'>Coding Skills vs Logical Quotient Rating by Suggest Role</h4>", unsafe_allow_html=True)
        img_path_3 = os.path.join(STATIC_DIR, "coding_vs_logical.png")
        if os.path.exists(img_path_3):
            st.image(img_path_3, use_container_width=True)
        else:
            st.info("Visualizations not found. Run eda.py script first.")
        st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("""
<div class='footer'>
    <p>🎓 Career Path Prediction and Guidance System | Intern Project | Built with Streamlit, Scikit-Learn, XGBoost, LightGBM & CatBoost</p>
</div>
""", unsafe_allow_html=True)
