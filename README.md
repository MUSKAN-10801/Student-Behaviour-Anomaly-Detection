
# Personalized Multimodal Anomaly Detection for Student Behavioural Changes

An ML-based student behaviour analytics system that predicts academic performance and identifies unusual behavioural patterns using academic, behavioural, and self-reported emotional indicators.

## Project Overview

Students may experience changes in academic performance, attendance, sleep, motivation, mood, stress, and social engagement.

This project uses machine learning to:
- Predict student academic performance.
- Identify unusual behavioural patterns.
- Compare supervised and unsupervised anomaly detection models.
- Present results through an interactive dashboard.
- Maintain prediction history and export results as CSV.

The system is designed as an early-support tool. Its predictions are indicators for further review, not medical or psychological diagnoses.

## Objectives

1. Analyze student academic and behavioural patterns.
2. Engineer weekly changes and personalized behavioural indicators.
3. Select important features using Forward Feature Selection.
4. Predict academic performance using regression models.
5. Detect anomalies using supervised and unsupervised learning.
6. Provide an interactive interface for predictions and analysis.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Flask
- Streamlit
- Joblib
- Jupyter Notebook

## Machine Learning Algorithms

### Academic Performance Prediction

**Ridge Regression**
- Linear regression with L2 regularization.
- Helps reduce overfitting.

**K-Nearest Neighbors Regression**
- Predicts scores using nearby observations.
- Uses similarity between student records.

### Anomaly Detection

**Gaussian Naive Bayes**
- Supervised classification algorithm.
- Predicts whether a record is normal or anomalous.

**Isolation Forest**
- Unsupervised anomaly detection algorithm.
- Identifies unusual observations by isolating them.

### Feature Selection

**Forward Feature Selection**
- Starts with an empty feature set.
- Adds useful features one by one.
- Selects features that improve model performance.

## Dataset

The project uses a longitudinal student dataset containing:

- 120 students
- 20 weeks of observations per student
- 2,400 total records
- 44 original columns

The dataset includes academic performance, attendance, assignments, sleep, screen time, mood, stress, motivation, energy, and social engagement indicators.

## Important Features

The selected features include:

1. Assignment completion percentage
2. Previous week performance score
3. Average sleep hours
4. Attendance percentage
5. Weekly attendance change
6. Non-academic screen time
7. Social engagement
8. Weekly energy-level change
9. Self-reported mood
10. Self-reported stress

## Model Evaluation

### Regression

Models are evaluated using:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared score

Ridge Regression achieved a lower average MAE than KNN Regression in the current evaluation.

### Anomaly Detection

Models are evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Current cross-validation results:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Gaussian Naive Bayes | 0.9358 | 0.5366 | 0.1401 | 0.2222 |
| Isolation Forest | 0.8846 | 0.1552 | 0.1720 | 0.1631 |

Gaussian Naive Bayes achieved the higher F1-score in the current evaluation.

**Note:** The anomaly labels in the dataset are generated labels. These results measure agreement with those labels and do not independently establish real-world student anomalies. Accuracy should also be interpreted carefully because the dataset is imbalanced.

## Project Structure

```text
Student-Behaviour-Anomaly-Detection/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_Feature_Engineering.ipynb
│   ├── 04_Feature_Selection.ipynb
│   ├── 05_Regression_Models.ipynb
│   └── 06_Anomaly_Detection.ipynb
│
├── src/
│   ├── components/
│   ├── pipeline/
│   └── utils/
│
├── artifacts/
│   ├── models/
│   ├── preprocessors/
│   ├── feature_selector/
│   └── evaluation/
│
├── app/
│   ├── app.py
│   └── streamlit_app.py
│
├── reports/
│   ├── figures/
│   ├── anomaly_model_comparison.csv
│   └── anomaly_detection_report.txt
│
├── requirements.txt
├── README.md
└── main.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd Student-Behaviour-Anomaly-Detection
```

Replace the GitHub URL with your repository URL.

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

The application has a Flask backend and a Streamlit frontend.

### Terminal 1: Start Flask backend

```bash
python app/app.py
```

Backend URL:

```text
http://127.0.0.1:5000
```

### Terminal 2: Start Streamlit frontend

```bash
streamlit run app/streamlit_app.py
```

The dashboard will open in your browser.

## Dashboard Features

- Student information input form
- Academic score prediction
- Ridge vs KNN score comparison chart
- Gaussian Naive Bayes anomaly detection
- Isolation Forest anomaly detection
- Prediction history
- Prediction comparison chart
- CSV download functionality

## Future Scope

- Integrate real-world longitudinal student datasets.
- Improve anomaly detection recall.
- Add explainable AI techniques such as SHAP.
- Develop personalized student baselines using more historical observations.
- Add secure student authentication and data storage.
- Provide trend analysis and early-support recommendations.
- Deploy the application to a cloud platform.

## Limitations

- The current dataset is synthetic.
- Generated anomaly labels may not represent independently verified behavioural changes.
- Model predictions depend on the quality of input data.
- The dashboard's prediction history is stored in session memory and is not permanent.
- The system should support human review rather than automatically making decisions about students.

## Conclusion

This project demonstrates how machine learning can combine academic, behavioural, and self-reported emotional indicators to predict academic performance and identify unusual patterns.

It provides an interactive approach to student behaviour analytics and can be extended with real-world data, improved models, and explainable AI.

---

**Developed as an academic machine learning project.**
