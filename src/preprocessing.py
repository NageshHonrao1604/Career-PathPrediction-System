import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, LabelEncoder

def preprocess_dataset():
    # Paths
    project_dir = r"D:\career-guidance-system"
    dataset_path = os.path.join(project_dir, "data", "PS2_Dataset_Clean.csv")
    models_dir = os.path.join(project_dir, "models")
    
    # Load dataset
    df = pd.read_csv(dataset_path)
    
    # Clean column names (strip whitespace)
    df.columns = df.columns.str.strip()
    
    # Clean categorical values (strip whitespace)
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.strip()
        
    # --- Feature Engineering (as suggested by the mentor) ---
    # Convert ordinal skills to numeric mapping first for calculations
    skill_level_map = {'poor': 0, 'medium': 1, 'excellent': 2}
    df['reading_numeric'] = df['reading and writing skills'].map(skill_level_map)
    
    # 1. Tech score index (combining coding capabilities and logical quotient)
    df['TechScore'] = (df['coding skills rating'] + df['Logical quotient rating']) / 2.0
    
    # 2. Interpersonal score index (combining public speaking points and reading skills)
    df['InterpersonalScore'] = (df['public speaking points'] + df['reading_numeric']) / 2.0
    
    # Drop temp column
    df = df.drop(columns=['reading_numeric'])
    
    # Define mapping dictionaries for manual encoding
    binary_yes_no_map = {'yes': 1, 'no': 0}
    management_technical_map = {'Management': 0, 'Technical': 1}
    hard_smart_map = {'smart worker': 0, 'hard worker': 1}
    
    # Apply manual encoding
    df['self-learning capability?'] = df['self-learning capability?'].map(binary_yes_no_map)
    df['Extra-courses did'] = df['Extra-courses did'].map(binary_yes_no_map)
    df['Taken inputs from seniors or elders'] = df['Taken inputs from seniors or elders'].map(binary_yes_no_map)
    df['worked in teams ever?'] = df['worked in teams ever?'].map(binary_yes_no_map)
    df['Introvert'] = df['Introvert'].map(binary_yes_no_map)
    
    df['Management or Technical'] = df['Management or Technical'].map(management_technical_map)
    df['hard/smart worker'] = df['hard/smart worker'].map(hard_smart_map)
    
    df['reading and writing skills'] = df['reading and writing skills'].map(skill_level_map)
    df['memory capability score'] = df['memory capability score'].map(skill_level_map)
    
    # Features and Target
    X = df.drop(columns=['Suggested Job Role'])
    y = df['Suggested Job Role']
    
    # Target Encoding
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Identify Nominal Features to One-Hot Encode
    nominal_cols = [
        'certifications',
        'workshops',
        'Interested subjects',
        'interested career area',
        'Type of company want to settle in?',
        'Interested Type of Books'
    ]
    
    # Identify Numerical & Engineered Features to Scale
    scale_cols = [
        'Logical quotient rating',
        'hackathons',
        'coding skills rating',
        'public speaking points',
        'TechScore',
        'InterpersonalScore'
    ]
    
    # One-hot encode nominal columns
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_nominal_encoded = ohe.fit_transform(X[nominal_cols])
    nominal_feature_names = ohe.get_feature_names_out(nominal_cols)
    
    # Scale numerical columns
    scaler = MinMaxScaler()
    X_scaled_numeric = scaler.fit_transform(X[scale_cols])
    
    # Rest of the features that are already mapped (binary / ordinal)
    other_cols = [col for col in X.columns if col not in nominal_cols + scale_cols]
    X_other = X[other_cols].values
    
    # Combine all processed features
    X_processed = np.hstack((X_scaled_numeric, X_other, X_nominal_encoded))
    
    # Save preprocessor structure
    preprocessor = {
        'binary_yes_no_map': binary_yes_no_map,
        'management_technical_map': management_technical_map,
        'hard_smart_map': hard_smart_map,
        'skill_level_map': skill_level_map,
        'nominal_cols': nominal_cols,
        'scale_cols': scale_cols,
        'other_cols': other_cols,
        'ohe': ohe,
        'scaler': scaler,
        'le': le,
        'feature_names': scale_cols + other_cols + list(nominal_feature_names)
    }
    
    # Split into train/test (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f"Original Train shape: {X_train.shape}")
    
    # --- Custom Data Balancing Logic (as recommended by mentor) ---
    # Oversample minority classes in the training set to resolve class imbalance
    unique_classes, class_counts = np.unique(y_train, return_counts=True)
    max_count = np.max(class_counts)
    
    X_balanced_list = []
    y_balanced_list = []
    
    for cls in unique_classes:
        cls_indices = np.where(y_train == cls)[0]
        cls_X = X_train[cls_indices]
        cls_y = y_train[cls_indices]
        
        # Resample with replacement to match max_count
        resample_idx = np.random.choice(len(cls_indices), size=max_count, replace=True)
        X_balanced_list.append(cls_X[resample_idx])
        y_balanced_list.append(cls_y[resample_idx])
        
        X_train_balanced = np.vstack(X_balanced_list)
        y_train_balanced = np.hstack(y_balanced_list)
        
    print(f"Balanced Train shape: {X_train_balanced.shape} (balanced class sizes = {max_count})")
    
    # Save preprocessor and data
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(preprocessor, os.path.join(models_dir, "preprocessor.pkl"))
    np.savez_compressed(
        os.path.join(models_dir, "preprocessed_data.npz"),
        X_train=X_train_balanced, X_test=X_test,
        y_train=y_train_balanced, y_test=y_test
    )
    print("Preprocessor and split data successfully saved to models/ directory!")

if __name__ == "__main__":
    preprocess_dataset()
