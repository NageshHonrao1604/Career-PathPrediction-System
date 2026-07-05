import os
import json
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

def train_and_evaluate():
    # Paths
    project_dir = r"D:\career-guidance-system"
    models_dir = os.path.join(project_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    
    # Load preprocessed data
    data = np.load(os.path.join(models_dir, "preprocessed_data.npz"))
    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']
    
    # Load preprocessor to get target classes
    preprocessor = joblib.load(os.path.join(models_dir, "preprocessor.pkl"))
    target_names = list(preprocessor['le'].classes_)
    
    print("Training shapes:")
    print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  X_test: {X_test.shape}, y_test: {y_test.shape}")
    
    results = {}
    
    # ------------------ 1. Deep Learning Model (sklearn MLPClassifier) ------------------
    print("\n--- Training Deep Learning Model (sklearn MLPClassifier) ---")
    
    dl_model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        solver='adam',
        alpha=0.005,
        batch_size=32,
        learning_rate_init=0.001,
        max_iter=150,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15,
        verbose=False
    )
    
    dl_model.fit(X_train, y_train)
    
    # Save DL model
    dl_model_path = os.path.join(models_dir, "dl_model.pkl")
    joblib.dump(dl_model, dl_model_path)
    print(f"Neural Network model saved to: {dl_model_path}")
    
    # Evaluate DL model
    dl_preds = dl_model.predict(X_test)
    dl_acc = accuracy_score(y_test, dl_preds)
    dl_precision, dl_recall, dl_f1, _ = precision_recall_fscore_support(y_test, dl_preds, average='weighted')
    
    print(f"Neural Network Accuracy: {dl_acc:.4f}")
    
    loss_curve = [float(x) for x in dl_model.loss_curve_]
    val_scores = [float(x) for x in (dl_model.validation_scores_ if dl_model.validation_scores_ is not None else [])]
    
    results['Deep Learning (Neural Network)'] = {
        'accuracy': float(dl_acc),
        'precision': float(dl_precision),
        'recall': float(dl_recall),
        'f1': float(dl_f1),
        'confusion_matrix': confusion_matrix(y_test, dl_preds).tolist(),
        'history': {
            'loss': loss_curve,
            'val_accuracy': val_scores
        }
    }
    
    # ------------------ 2. XGBoost Classifier ------------------
    print("\n--- Training XGBoost Model ---")
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
        eval_metric='mlogloss'
    )
    xgb_model.fit(X_train, y_train)
    
    # Save XGBoost model
    xgb_model_path = os.path.join(models_dir, "xgb_model.json")
    xgb_model.save_model(xgb_model_path)
    print(f"XGBoost model saved to: {xgb_model_path}")
    
    # Evaluate XGBoost
    xgb_preds = xgb_model.predict(X_test)
    xgb_acc = accuracy_score(y_test, xgb_preds)
    xgb_precision, xgb_recall, xgb_f1, _ = precision_recall_fscore_support(y_test, xgb_preds, average='weighted')
    
    print(f"XGBoost Accuracy: {xgb_acc:.4f}")
    
    results['XGBoost'] = {
        'accuracy': float(xgb_acc),
        'precision': float(xgb_precision),
        'recall': float(xgb_recall),
        'f1': float(xgb_f1),
        'confusion_matrix': confusion_matrix(y_test, xgb_preds).tolist()
    }
    
    # ------------------ 3. LightGBM Classifier ------------------
    print("\n--- Training LightGBM Model ---")
    lgb_model = lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
        verbose=-1
    )
    lgb_model.fit(X_train, y_train)
    
    # Save LightGBM model
    lgb_model_path = os.path.join(models_dir, "lgb_model.pkl")
    joblib.dump(lgb_model, lgb_model_path)
    print(f"LightGBM model saved to: {lgb_model_path}")
    
    # Evaluate LightGBM
    lgb_preds = lgb_model.predict(X_test)
    lgb_acc = accuracy_score(y_test, lgb_preds)
    lgb_precision, lgb_recall, lgb_f1, _ = precision_recall_fscore_support(y_test, lgb_preds, average='weighted')
    
    print(f"LightGBM Accuracy: {lgb_acc:.4f}")
    results['LightGBM'] = {
        'accuracy': float(lgb_acc),
        'precision': float(lgb_precision),
        'recall': float(lgb_recall),
        'f1': float(lgb_f1),
        'confusion_matrix': confusion_matrix(y_test, lgb_preds).tolist()
    }
    
    # ------------------ 4. CatBoost Classifier ------------------
    print("\n--- Training CatBoost Model ---")
    cb_info_dir = os.path.join(models_dir, "catboost_info")
    os.makedirs(cb_info_dir, exist_ok=True)
    
    cb_model = cb.CatBoostClassifier(
        iterations=100,
        learning_rate=0.05,
        depth=4,
        random_state=42,
        verbose=0,
        train_dir=cb_info_dir
    )
    cb_model.fit(X_train, y_train)
    
    # Save CatBoost model
    cb_model_path = os.path.join(models_dir, "catboost_model.cbm")
    cb_model.save_model(cb_model_path)
    print(f"CatBoost model saved to: {cb_model_path}")
    
    # Evaluate CatBoost
    cb_preds = cb_model.predict(X_test).flatten()
    cb_acc = accuracy_score(y_test, cb_preds)
    cb_precision, cb_recall, cb_f1, _ = precision_recall_fscore_support(y_test, cb_preds, average='weighted')
    
    print(f"CatBoost Accuracy: {cb_acc:.4f}")
    results['CatBoost'] = {
        'accuracy': float(cb_acc),
        'precision': float(cb_precision),
        'recall': float(cb_recall),
        'f1': float(cb_f1),
        'confusion_matrix': confusion_matrix(y_test, cb_preds).tolist()
    }
    
    # Save all results to a JSON file
    results_path = os.path.join(models_dir, "evaluation_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\nAll model metrics saved to: {results_path}")

if __name__ == "__main__":
    train_and_evaluate()
