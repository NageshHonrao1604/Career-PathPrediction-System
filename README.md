# Career Path Prediction and Guidance System 🚀

An AI-powered talent mapping and career planning dashboard that analyzes student academic scores, technical skills, workshops, certifications, and personality indicators to predict optimal professional career paths.

Designed as a premium, high-performance interface built with **Streamlit**, **Scikit-Learn**, **XGBoost**, **LightGBM**, and **CatBoost**.

---

## 🌟 Key Features
* **Multi-Algorithm Engine**: Evaluates and compares predictions across multiple machine learning and deep learning models (LightGBM, XGBoost, Neural Networks, CatBoost).
* **Comprehensive Student Profiling**: Collects academic grades, coding capabilities, workshop/certifications, and soft-skill metrics (19 profile dimensions).
* **Dynamic Action Plans & Course Recommendations**: Provides a structured roadmap and certified course suggestions mapping to the predicted career track.
* **Premium Dark Mode UI**: Replicates a modern space-dark theme with customized sliders, progress bars, checkmarks, and visual card layouts.
* **Performance Analytics Tab**: Interactive visualization of training metrics, validation curves, and exploratory data analysis (EDA).

---

## 📂 Project Structure
```text
career-guidance-system/
├── data/
│   ├── PS2_Dataset.csv            # Raw student profile records
│   └── PS2_Dataset_Clean.csv      # Clean aligned training data
├── models/
│   ├── preprocessor.pkl           # Saved encoder & scaling pipeline
│   ├── xgb_model.json             # Trained XGBoost model
│   ├── lgb_model.pkl              # Trained LightGBM model
│   ├── dl_model.pkl               # Trained Neural Network (MLP)
│   ├── catboost_model.cbm         # Trained CatBoost model
│   └── evaluation_results.json    # JSON storage of model metrics
├── src/
│   ├── preprocessing.py           # Feature engineering & scaling pipeline
│   ├── train_models.py            # Model training & serialization script
│   ├── eda.py                     # Data distribution & correlation plots
│   ├── recommendations.py         # Course mapping & career steps
│   └── verify.py                  # CLI profile verification test
├── static/
│   └── *.png                      # Generated EDA diagrams & distributions
├── app.py                         # Streamlit dashboard interface
└── .gitignore                     # Repository file exclusion rules
```

---

## 🛠️ Local Installation & Running

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/career-path-prediction-system.git
cd career-path-prediction-system
```

### 2. Set up virtual environment & dependencies
```bash
# Create environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Install requirements
pip install streamlit scikit-learn xgboost lightgbm catboost numpy pandas openpyxl plotly matplotlib seaborn tensorflow
```

### 3. Run Preprocessing and Model Training
```bash
python src/preprocessing.py
python src/train_models.py
python src/eda.py
```

### 4. Start the Dashboard
```bash
streamlit run app.py
```

---

## 📊 Model Accuracies
The system evaluates student profiles with high reliability:
* **LightGBM**: 94.64%
* **XGBoost**: 93.41%
* **CatBoost**: 83.71%
* **Neural Network (MLP)**: 81.90%
