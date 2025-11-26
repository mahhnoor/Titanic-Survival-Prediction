# Titanic-Survival-Prediction

# 🚢 Project: Titanic Survival Prediction

### Goal: **Binary Classification** using the classic Kaggle Titanic Dataset

This project performs a comprehensive Machine Learning analysis to predict whether a passenger survived the sinking of the RMS Titanic. The analysis follows the standard data science workflow, culminating in a highly accurate predictive model.

---

## 💻 1. Workflow Summary

The project covers all phases of a typical classification pipeline:

* **Exploratory Data Analysis (EDA):** Initial cleaning, handling missing values, and visualizing key variable relationships.
* **Feature Engineering:** Creating new, powerful features (like `Title` and `IsAlone`).
* **Data Preprocessing:** Transforming categorical data into a numerical format suitable for modeling.
* **Modeling & Evaluation:** Training and comparing two different classification algorithms.

---

## 📊 2. Key Findings from EDA

Initial analysis quickly revealed the strongest determinants of survival:

* **Gender:** Females had a significantly higher survival rate than males.
* **Passenger Class (`Pclass`):** Survival rate was directly correlated with class, with **1st class** passengers having the highest chance of survival.

### Feature Engineering Highlights

We engineered two key features to improve model performance:

| New Feature | Creation Method | Purpose |
| :--- | :--- | :--- |
| **`FamilySize` / `IsAlone`** | Combined `SibSp` (siblings/spouse) and `Parch` (parents/children) and created a binary flag for passengers traveling alone. | Traveling alone proved to be a major predictor of non-survival. |
| **`Title`** | Extracted titles (`Mr`, `Miss`, `Master`, `Mrs`, etc.) from the `Name` column using regular expressions and grouped less common titles into 'Other'. | Titles often capture social status and age more effectively than the raw `Age` column. |

---

## 🧠 3. Model Performance

The cleaned and engineered data was split into an **80% Training Set** and a **20% Test Set**. Two models were trained and evaluated on the unseen test data.

### Final Model Comparison

| Model | Technique | Final Accuracy |
| :--- | :--- | :--- |
| **Logistic Regression** | Linear Classification | $80.45\%$ |
| **Random Forest** | Ensemble/Non-Linear Classification | **$82.68\%$** |

### Detailed Evaluation (Logistic Regression)

The $80.45\%$ accurate Logistic Regression model's performance on the **Survival (Class 1)** prediction:

| Metric | Score | Interpretation |
| :--- | :--- | :--- |
| **Precision** | $0.77$ | When the model predicted survival, it was correct **77%** of the time (low false alarms). |
| **Recall** | $0.76$ | Of all the people who actually survived, the model correctly identified **76%** of them (low missed opportunities). |

The **Random Forest Classifier** achieved the best result, demonstrating that non-linear relationships captured by the ensemble method were crucial for higher accuracy on this dataset.

---

## 🛠️ 4. Technologies Used

* **Python 3.x**
* **Pandas & NumPy:** Data cleaning, manipulation, and numerical operations.
* **Seaborn & Matplotlib:** Data visualization.
* **Scikit-learn:** Data splitting, preprocessing, and machine learning models (`LogisticRegression`, `RandomForestClassifier`).

---

## 🚀 5. How to Replicate the Project

1.  **Clone the Repository:**
    ```bash
    git clone [Your-Repo-Link-Here]
    ```
2.  **Open the Notebook:** All analysis, cleaning, feature engineering, and modeling code is contained within the `titanic_analysis.ipynb` file.
