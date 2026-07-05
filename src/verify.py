import os
import joblib
import pandas as pd
import numpy as np
import xgboost as xgb
from recommendations import get_career_details

def verify_system():
    # Paths
    project_dir = r"D:\career-guidance-system"
    models_dir = os.path.join(project_dir, "models")
    
    print("--- Running Automated Verification Script ---")
    
    # 1. Load Preprocessor
    preprocessor_path = os.path.join(models_dir, "preprocessor.pkl")
    if os.path.exists(preprocessor_path):
        preprocessor = joblib.load(preprocessor_path)
        print("[OK] Preprocessor loaded successfully.")
    else:
        print("[ERR] Preprocessor not found at:", preprocessor_path)
        return
        
    # 2. Load Models
    xgb_path = os.path.join(models_dir, "xgb_model.json")
    dl_path = os.path.join(models_dir, "dl_model.pkl")
    
    if os.path.exists(xgb_path):
        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model(xgb_path)
        print("[OK] XGBoost model loaded successfully.")
    else:
        print("[ERR] XGBoost model not found at:", xgb_path)
        return
        
    if os.path.exists(dl_path):
        dl_model = joblib.load(dl_path)
        print("[OK] Neural Network model loaded successfully.")
    else:
        print("[ERR] Neural Network model not found at:", dl_path)
        return
        
    # 3. Form Mock Student Profile
    mock_student = pd.DataFrame([{
        'Logical quotient rating': 8,
        'hackathons': 4,
        'coding skills rating': 9,
        'public speaking points': 3,
        'self-learning capability?': 'yes',
        'Extra-courses did': 'yes',
        'certifications': 'app development',
        'workshops': 'testing',
        'reading and writing skills': 'excellent',
        'memory capability score': 'excellent',
        'Interested subjects': 'programming',
        'interested career area': 'developer',
        'Type of company want to settle in?': 'Product based',
        'Taken inputs from seniors or elders': 'yes',
        'Interested Type of Books': 'Science fiction',
        'Management or Technical': 'Technical',
        'hard/smart worker': 'smart worker',
        'worked in teams ever?': 'yes',
        'Introvert': 'no'
    }])
    
    # --- Feature Engineering for Verification ---
    mock_student['TechScore'] = (mock_student['coding skills rating'] + mock_student['Logical quotient rating']) / 2.0
    mock_student['InterpersonalScore'] = (mock_student['public speaking points'] + 2) / 2.0  # Mapped 'excellent' reading skill to 2.0
    
    # 4. Preprocess mock data
    print("\nPreprocessing mock student profile...")
    bin_map = preprocessor['binary_yes_no_map']
    for col in ['self-learning capability?', 'Extra-courses did', 'Taken inputs from seniors or elders', 'worked in teams ever?', 'Introvert']:
        mock_student[col] = mock_student[col].map(bin_map)
        
    mock_student['Management or Technical'] = mock_student['Management or Technical'].map(preprocessor['management_technical_map'])
    mock_student['hard/smart worker'] = mock_student['hard/smart worker'].map(preprocessor['hard_smart_map'])
    
    skill_map = preprocessor['skill_level_map']
    mock_student['reading and writing skills'] = mock_student['reading and writing skills'].map(skill_map)
    mock_student['memory capability score'] = mock_student['memory capability score'].map(skill_map)
    
    nominal_cols = preprocessor['nominal_cols']
    scale_cols = preprocessor['scale_cols']
    other_cols = preprocessor['other_cols']
    
    X_nom = preprocessor['ohe'].transform(mock_student[nominal_cols])
    X_scaled = preprocessor['scaler'].transform(mock_student[scale_cols])
    X_other = mock_student[other_cols].values
    
    X_proc = np.hstack((X_scaled, X_other, X_nom))
    print(f"Preprocessed input shape: {X_proc.shape} (Expected: (1, 89))")
    
    # 5. Predict and Parse Recommendations
    # Predict using Neural Network
    dl_pred_class = dl_model.predict(X_proc)[0]
    dl_role = preprocessor['le'].inverse_transform([dl_pred_class])[0]
    print(f"\nNeural Network Prediction: {dl_role}")
    
    # Predict using XGBoost
    xgb_pred_class = xgb_model.predict(X_proc)[0]
    xgb_role = preprocessor['le'].inverse_transform([xgb_pred_class])[0]
    print(f"XGBoost Prediction: {xgb_role}")
    
    # Get Career Details for the prediction
    print("\nRetrieving recommendations for Neural Network prediction...")
    rec = get_career_details(dl_role)
    print(f"  Role: {rec['role']}")
    print(f"  Track: {rec['track']}")
    print("  Recommended Courses:")
    for course in rec['courses']:
        print(f"    - {course}")
    print("  Action Plan:")
    for step in rec['action_plan']:
        print(f"    - {step}")
        
    print("\n[OK] Verification test completed successfully!")

if __name__ == "__main__":
    verify_system()
