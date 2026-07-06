# Airbnb Logistic Regression

A machine learning project that trains and evaluates a Logistic Regression model to predict whether an Airbnb host is a **Superhost**. The project covers the complete machine learning workflow using scikit-learn, including data preparation, hyperparameter tuning, model evaluation, feature selection, and model persistence.

## Features

- Data preprocessing and feature selection
- Train/test data split
- Logistic Regression model training
- Hyperparameter tuning with GridSearchCV
- Model evaluation using:
  - Confusion Matrix
  - Accuracy
  - Precision-Recall Curve
  - ROC Curve
  - Area Under the Curve (AUC)
- Feature selection using SelectKBest
- Save and reload trained models with Pickle

## Technologies Used

- Python
- pandas
- NumPy
- scikit-learn
- seaborn
- matplotlib
- pickle
- Jupyter Notebook

## Files

- `ModelSelectionForLogisticRegression.ipynb` — Complete notebook containing the machine learning workflow.
- `airbnbData_train.csv` — Training dataset used in the project.
- `model_best.pkl` — Saved Logistic Regression model after hyperparameter tuning.

## Machine Learning Workflow

1. Load and prepare the Airbnb dataset.
2. Separate features and labels.
3. Split the data into training and testing sets.
4. Train a baseline Logistic Regression model.
5. Evaluate model performance.
6. Tune the regularization parameter (`C`) using GridSearchCV.
7. Compare the default and optimized models using Precision-Recall and ROC curves.
8. Compute the Area Under the ROC Curve (AUC).
9. Perform feature selection with SelectKBest.
10. Save the best-performing model using Pickle.

## Results

The optimized Logistic Regression model achieved a slightly higher performance than the default model after hyperparameter tuning.

Example evaluation metrics:

- Default Model Accuracy: **80.66%**
- Optimized Model Accuracy: **80.81%**
- Default AUC: **0.8229**
- Optimized AUC: **0.8235**

## What I Learned

Through this project, I practiced:

- Building binary classification models
- Training Logistic Regression models with scikit-learn
- Hyperparameter tuning using GridSearchCV
- Evaluating classifiers using multiple performance metrics
- Interpreting Precision-Recall and ROC curves
- Selecting important features with SelectKBest
- Saving and loading machine learning models with Pickle

## Running the Project

1. Clone the repository:

```bash
git clone https://github.com/Jenpj234/airbnb-logistic-regression.git
```

2. Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

3. Launch Jupyter Notebook:

```bash
jupyter notebook
```

4. Open:

```
ModelSelectionForLogisticRegression.ipynb
```

and run the notebook from top to bottom.
