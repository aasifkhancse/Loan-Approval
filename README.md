
# 🏦 Loan Approval Prediction | Machine Learning Classification

A Machine Learning-based Loan Approval Prediction System developed using Python and classification algorithms. This project analyzes applicant financial and personal information to predict whether a loan application is likely to be approved or rejected.

The project implements an end-to-end Machine Learning workflow, including data preprocessing, exploratory data analysis (EDA), feature engineering, model training, performance evaluation, and model serialization using Pickle.

---

## 📌 Project Overview

The Loan Approval Prediction project aims to automate the analysis of loan applications using Machine Learning classification techniques.

The system evaluates applicant information such as income, credit score, debt-to-income ratio, and other financial characteristics to predict loan approval outcomes.

Multiple classification algorithms are trained and compared using evaluation metrics such as Accuracy, Precision, Recall, and F1-Score.

The project also saves the trained Machine Learning model and preprocessing objects for future prediction and deployment.

---

## 🚀 Project Objectives

- Analyze loan applicant datasets.
- Perform data cleaning and preprocessing.
- Handle missing and inconsistent values.
- Perform Exploratory Data Analysis (EDA).
- Encode categorical variables.
- Apply feature scaling.
- Perform feature engineering.
- Train multiple classification algorithms.
- Compare model performance.
- Select a suitable predictive model.
- Save trained models and preprocessing objects.
- Prepare the model for future application deployment.

---

## ✨ Key Features

### 📊 Data Analysis

- Dataset inspection and statistical analysis.
- Missing value identification.
- Numerical and categorical feature analysis.
- Loan approval distribution analysis.

### 🧹 Data Preprocessing

- Mean imputation for missing numerical values.
- Mode imputation for missing categorical values.
- Removal of unnecessary applicant ID columns.
- Categorical feature encoding.
- Feature scaling using StandardScaler.

### 🔍 Exploratory Data Analysis

- Loan approval distribution visualization.
- Applicant income analysis.
- Financial characteristic analysis.
- Feature relationship visualization.
- Correlation analysis.

### ⚙️ Feature Engineering

- Creation of squared features for `DTI_Ratio`.
- Creation of squared features for `Credit_Score`.
- One-hot encoding.
- Feature correlation analysis.

### 🤖 Machine Learning

- Training multiple classification algorithms.
- Training and testing dataset separation.
- Model comparison.
- Performance evaluation.
- Random Forest model selection.

### 💾 Model Persistence

- Save the trained Random Forest model.
- Save the fitted StandardScaler.
- Save the OneHotEncoder.
- Save the feature-column list using Pickle.

---

## 🔄 Machine Learning Workflow

The project follows a structured end-to-end Machine Learning pipeline.

1. **Data Collection**
   - Load the loan approval dataset.
   - Inspect dataset structure and dimensions.

2. **Data Preprocessing**
   - Handle missing values.
   - Remove unnecessary columns.
   - Encode categorical variables.
   - Prepare features and target variables.

3. **Exploratory Data Analysis (EDA)**
   - Analyze data distributions.
   - Visualize applicant financial information.
   - Identify relationships between features.

4. **Feature Engineering**
   - Create polynomial features for selected columns.
   - Apply one-hot encoding.
   - Analyze feature correlations.

5. **Data Splitting**
   - Split the dataset into training and testing sets.
   - Use an 80:20 train-test ratio.

6. **Feature Scaling**
   - Apply StandardScaler where required.

7. **Model Training**
   - Train multiple classification algorithms.
   - Compare model performance.

8. **Model Evaluation**
   - Calculate accuracy, precision, recall, and F1-score.
   - Generate confusion matrices.

9. **Model Selection**
   - Compare classification results.
   - Select a suitable predictive model.

10. **Model Saving**
    - Export the trained model.
    - Save preprocessing objects using Pickle.

---

## 🧠 Machine Learning Algorithms

The project explores the following classification algorithms:

| No. | Algorithm |
|---:|---|
| 1 | Logistic Regression |
| 2 | Gaussian Naive Bayes |
| 3 | Bernoulli Naive Bayes |
| 4 | Decision Tree Classifier |
| 5 | Random Forest Classifier |
| 6 | Extra Trees Classifier |
| 7 | Gradient Boosting Classifier |
| 8 | Bagging Classifier |
| 9 | AdaBoost Classifier |
| 10 | K-Nearest Neighbors (KNN) |
| 11 | Support Vector Classifier (SVC) |
| 12 | Multi-Layer Perceptron (MLP) |
| 13 | XGBoost |
| 14 | LightGBM |

---

## 📈 Model Evaluation Metrics

The classification models are evaluated using the following performance metrics:

| Metric | Description |
|---|---|
| Accuracy | Overall percentage of correct predictions. |
| Precision | Percentage of predicted approvals that are actually approved. |
| Recall | Percentage of actual approvals correctly identified. |
| F1-Score | Harmonic mean of precision and recall. |
| Confusion Matrix | Displays correct and incorrect predictions for each class. |

### 🏆 Model Selection

Random Forest was identified as the preferred model based on precision in the notebook's initial model comparison.

Additional model results, including LightGBM, are also explored.

**Note:** Final model performance should be verified by executing the complete notebook.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Jupyter Notebook | Development environment |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning algorithms |
| XGBoost | Gradient boosting classification |
| LightGBM | Gradient boosting framework |
| Pickle | Model and object serialization |
| Streamlit | Web application framework |

---

## 📚 Important Python Libraries

```python
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder

from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.naive_bayes import BernoulliNB

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import AdaBoostClassifier

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import streamlit as st
```

**Note:** These are representative libraries used for the project. Refer to the notebook for the exact imports and implementation.

---

## 🏗️ Project Architecture

The application follows an end-to-end Machine Learning architecture.

```text
             Loan Approval System
                      |
                      v
               Dataset Loading
                      |
                      v
               Data Inspection
                      |
                      v
              Data Preprocessing
                      |
                      v
                Data Cleaning
                      |
                      v
                 EDA Analysis
                      |
                      v
              Feature Engineering
                      |
                      v
              Feature Encoding
                      |
                      v
              Feature Scaling
                      |
                      v
              Train-Test Split
                      |
                      v
               Model Training
                      |
                      v
             Model Comparison
                      |
                      v
              Model Evaluation
                      |
                      v
              Random Forest
                      |
                      v
                Model Saving
                      |
                      v
              Pickle Artifacts
                      |
                      v
             Streamlit Application
                      |
                      v
             Loan Prediction
```

---

## 📂 Repository Structure

```text
Loan-Approval/
│
├── Loan_Approver_Note_Book.ipynb
│
├── app.py
│
├── loan_approval_data.csv
│
├── loan_approval_model.pkl
│
├── scaler.pkl
│
├── onehot_encoder.pkl
│
├── feature_columns.pkl
│
├── requirements.txt
│
├── LICENSE
│
└── README.md
```

### 📄 File Description

| File | Description |
|---|---|
| `Loan_Approver_Note_Book.ipynb` | Main Machine Learning notebook |
| `app.py` | Streamlit application source code |
| `loan_approval_data.csv` | Loan approval dataset |
| `loan_approval_model.pkl` | Trained Random Forest model |
| `scaler.pkl` | Fitted StandardScaler |
| `onehot_encoder.pkl` | Fitted OneHotEncoder |
| `feature_columns.pkl` | Feature names and training order |
| `requirements.txt` | Python dependencies |
| `LICENSE` | MIT License |
| `README.md` | Project documentation |

**Note:** The `.pkl` files are generated when the final notebook cell is executed. The dataset is not included in the repository and must be provided separately. Check the actual repository contents before assuming every listed file is present in a fresh clone.

---

## 📁 Dataset Information

The project uses a dataset named:

```text
loan_approval_data.csv
```

The notebook currently reads the dataset from Google Drive:

```python
df = pd.read_csv(
    "/content/drive/MyDrive/My Work/loan_approval_data.csv"
)
```

### 📋 Dataset Configuration

If running the notebook locally, update the dataset path:

```python
df = pd.read_csv("loan_approval_data.csv")
```

**Important:** The dataset is not included in this repository. Provide the dataset separately before executing the notebook.

---

## ⚙️ Installation and Configuration

### 📋 Prerequisites

Install the following software:

- Python 3.9 or compatible version.
- Jupyter Notebook.
- Git.
- VS Code or PyCharm.
- Required Python libraries.

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/aasifkhancse/Loan-Approval.git
```

### 2️⃣ Navigate to the Project Directory

```bash
cd Loan-Approval
```

### 3️⃣ Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

**Activate the environment:**

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4️⃣ Install Required Dependencies

```bash
pip install -r requirements.txt
```

Alternatively, install the libraries manually:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm streamlit jupyter
```

---

## 🚀 Run the Streamlit Application

Follow the steps below to run the project locally.

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/aasifkhancse/Loan-Approval.git
```

### 2️⃣ Navigate to the Project Directory

```bash
cd Loan-Approval
```

### 3️⃣ Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

### 4️⃣ Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 5️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 6️⃣ Generate Model Files

Before launching the application:

- Provide the required dataset.
- Execute the Machine Learning notebook.
- Generate the trained model and preprocessing files.
- Ensure all required `.pkl` files are available in the project directory.

### 7️⃣ Run the Streamlit Application

```bash
streamlit run app.py
```

### 8️⃣ Open the Application

Visit the following URL in your browser:

```text
http://localhost:8501
```

**Note:** The Streamlit application requires a compatible `app.py` implementation and the trained model artifacts. The actual prediction functionality depends on the implementation in that file.

---

## 💻 How to Run the Jupyter Notebook

```text
1. Clone the repository.
2. Navigate to the project directory.
3. Create and activate a virtual environment.
4. Install the required dependencies.
5. Provide the loan approval dataset.
6. Update the dataset path in the notebook.
7. Launch Jupyter Notebook.
8. Open Loan_Approver_Note_Book.ipynb.
9. Execute all cells sequentially.
10. Review the model evaluation results.
11. Generate the trained model and preprocessing files.
```

---

## 💾 Model Artifacts

The notebook saves the following Machine Learning artifacts:

| File | Purpose |
|---|---|
| `loan_approval_model.pkl` | Trained Random Forest model |
| `scaler.pkl` | Fitted StandardScaler |
| `onehot_encoder.pkl` | Fitted OneHotEncoder |
| `feature_columns.pkl` | Feature names and training order |

### 📤 Model Serialization

Pickle is used to save trained Machine Learning models and preprocessing objects.

**Example:**

```python
import pickle

with open("loan_approval_model.pkl", "wb") as file:
    pickle.dump(model, file)
```

### 📥 Model Loading

```python
import pickle

with open("loan_approval_model.pkl", "rb") as file:
    model = pickle.load(file)
```

**Important:** Load Pickle files only from trusted sources. The model's input preprocessing and feature order must match the training pipeline.

---

## 🎯 Core Machine Learning Concepts Implemented

- Supervised Machine Learning.
- Classification Algorithms.
- Data Cleaning and Preprocessing.
- Exploratory Data Analysis.
- Feature Engineering.
- One-Hot Encoding.
- Feature Scaling.
- Training and Testing.
- Model Evaluation.
- Confusion Matrix.
- Model Comparison.
- Model Serialization.
- Predictive Analytics.
- Model Deployment.

---

## 🔮 Limitations and Future Improvements

The project can be extended with additional Machine Learning and application capabilities.

- Implement Scikit-learn Pipelines and ColumnTransformer.
- Prevent data leakage during preprocessing.
- Perform hyperparameter tuning.
- Apply cross-validation.
- Perform feature importance analysis.
- Evaluate fairness and potential bias in loan approval predictions.
- Develop an interactive web application using Flask or Streamlit.
- Integrate a database for applicant information.
- Deploy the trained model using a cloud platform.
- Implement real-time loan prediction.
- Add model monitoring and performance tracking.

---

## ⚠️ Disclaimer

This project is developed for educational and Machine Learning practice purposes.

It is not intended to be used as a production loan-underwriting system.

Real-world lending decisions require proper model validation, fairness assessment, explainability, security controls, regulatory compliance, and human oversight.

Only load Pickle files from trusted sources.

---

## 📜 License

This project is licensed under the **MIT License**.

See the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Aasif Khan**

- GitHub Profile: [@aasifkhancse](https://github.com/aasifkhancse)
- Project Repository: [Loan Approval Prediction](https://github.com/aasifkhancse/Loan-Approval)

---

## ℹ️ About

A Machine Learning classification project that predicts loan approval using applicant financial and personal information.

The project includes data preprocessing, exploratory data analysis, feature engineering, and multiple classification algorithms such as Logistic Regression, Random Forest, XGBoost, and LightGBM.

---

## ⭐ Support

If you find this project useful, consider giving the repository a ⭐ star on GitHub.

Your support and feedback are appreciated!
