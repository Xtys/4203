<<<<<<< HEAD
# INFS4203

# Track 1: Data-oriented project

Name: Brandon Loh Ming Fong 

Student Id: s47754764

#### **Project Overview**

This project applies data mining techniques to a real-world classification task using the dataset provided for INFS4203. The objective was to train a model that achieves the highest F1 score (positive class = 1) on the unseen test data (`test_data.csv`).

#### **Final Choices**

- **Preprocessing Methods:**

  - **Numerical features (25 columns)** — imputed using *median* values and scaled with *StandardScaler*.

  - **Categorical features (18 columns)** — imputed using *most frequent* values and encoded with *OneHotEncoder* (`handle_unknown="ignore"`).

  - Both transformations combined via a single **ColumnTransformer** to ensure consistency between training and test datasets.

  - Missing values handled before model training; no feature removal performed.


- **Anomaly Filtering:**

  - Conducted on standardized numeric data using a majority vote of three detectors:

  - Isolation Forest (`contamination=0.02`)

  - DBSCAN (`eps=1.5`, `min_samples=5`)

  - Local Outlier Factor (`n_neighbors=20`, `contamination=0.02`)

  - Approximately 2–3% of samples flagged as outliers and removed when using the filtered dataset.

  - However, cross-validation showed no improvement after filtering, so the **baseline dataset** was retained for final training.

- **Classification Model(s):**
  
  - Four classifiers were benchmarked: Decision Tree, Random Forest, k-Nearest Neighbour, and Naïve Bayes. Random Forest achieved the best and most stable cross-validated F1 score, so it was chosen for final tuning and testing.
  
- **Final Model:**

  - **Classifier:** `RandomForestClassifier`

  - **Random seed:** 42

  - **Class weighting:** `"balanced"` (to handle class imbalance of 0 : 1 ≈ 75 : 25)

  - **Hyperparameters used**: 

    ```python
    {
      'clf__n_estimators': 200,
      'clf__max_depth': 20,
      'clf__min_samples_split': 2,
      'clf__min_samples_leaf': 4,
      'clf__max_features': 'sqrt',
      'clf__class_weight': 'balanced'
    }
    ```

    

#### **Environment Description**

- OS: Linux Mint (Ubuntu-based).
- Programming Language: Python 3.11.
- Additional Installed Packages: pandas, numpy, scikit-learn, joblib (all was installed via pip, under miniconda)
- Zed code editor



#### **Reproduction Instructions**

1. Install dependencies: `pip install pandas numpy scikit-learn joblib`.

2. Place `main.py`, `train.csv` and `test_data.csv` in the project root or same folder.

3. Run: `python3 main.py` (note that model are saved)

   The main.py will run as follows: 

   | Stage                         | Description                                                  |
   | ----------------------------- | ------------------------------------------------------------ |
   | **Data Loading**              | Reads `train.csv` and `test_data.csv`. Splits the label column `Target (Col44)` from features. show dataset summary (shape, feature types, class distribution). |
   | **Preprocessing**             | Numerical features → median imputation → standardization.  Categorical features → most frequent imputation → one-hot encoding. Combined using `ColumnTransformer` to ensure consistent feature transformations between training and test data. |
   | **Baseline Model Comparison** | Evaluates 4 models: Decision Tree, Random Forest, kNN, Naïve Bayes.  Metric: 5-fold Stratified Cross-Validation F1-score.  I did this so we can have a benchmark to look at and know what is better model to use. |
   | **Anomaly Filtering**        | Applies **Isolation Forest**, **DBSCAN**, and **Local Outlier Factor** on standardized numeric data.  Rows are removed if ≥2 detectors classify them as anomalies.  Filtered dataset `Xf, yf` essentially remove outlier if they are flag as anomalies. |
   | **Dataset Selection**         | Performs quick Random Forest CV on both datasets (baseline vs filtered).  If the filtered dataset improves F1 by >0.01, it is chosen; otherwise, baseline is used. |
   | **Hyperparameter Tuning**     | Runs `GridSearchCV` (5-fold CV, scoring="f1") over the following grid: |

   ```python
   {
     'clf__n_estimators': [100, 200],
     'clf__max_depth': [None, 10, 20],
     'clf__min_samples_split': [2, 5],
     'clf__min_samples_leaf': [1, 2, 4],
     'clf__max_features': ['sqrt', 'log2', None],
     'clf__class_weight': [None, 'balanced']
   }
   
   ```

   

4. Final Cross-Validation Evaluation - Performs full 5-fold evaluation on the tuned model using the chosen dataset (baseline or filtered). 

5. Final Training & Testing - Trains the tuned Random Forest on the full training dataset, predicts labels for `test_data.csv`, and saves:

   - `s4775476_final_model.pkl`: Main tuned model used for prediction and `.infs4203` output
      - `s4775476_final_model_baseline.pkl`: Model trained on the baseline dataset.
      - `s4775476_final_model_filtered.pkl`: Model trained on the anomaly-filtered dataset. 
      - `s4775476.infs4203` (report)

#### **Additional Justifications**

This project adopts 5-fold Stratified Cross-Validation as the primary evaluation strategy. Each model (Decision Tree, Random Forest, k-NN, and Naïve Bayes) is trained and validated across five shuffled folds, ensuring balanced representation of both classes in each split. This method provides robust and unbiased generalization estimates without sacrificing training data size. I did not use a validation set because the dataset has only 11k samples which benefits more from cross-validation’s efficient use of all available data.

Model Reproducibility and Pipeline Justification:
The decision to maintain three serialized models (baseline, filtered, and final) reference the part "best practices" outlined in the Week 4 Coding Guide (model comparison and reproducibility) and Week 8 Guide (outlier and anomaly-filtering diagnostics).

Establishing a baseline model trained on unfiltered data provides a grounded reference, while the filtered variant isolates the impact of anomaly detection (Isolation Forest, DBSCAN, and LOF).  This way, the preprocessing decisions are empirically justified through cross-validated F1 evaluation.

The reason **majority-voting ensembles** were not implemented because Random Forest itself is already an ensemble-based classifier that aggregates predictions from multiple decorrelated decision trees through majority voting. Building an additional ensemble of ensembles (eg. hard voting between Random Forest, k-NN, and Naïve Bayes) would introduce redundant aggregation and risk increasing model variance without yielding clear interpretability or measurable performance improvement within the Week 4 evaluation framework.

In conclusion, if we really want to improve model performance which I think it require implementing advanced ensemble methods such as boosting (AdaBoost, Gradient Boosting) or hybrid stacking frameworks. These techniques could further enhance predictive accuracy but act as extensions to this project, as they fall outside the content covered in Weeks 2–8.
=======
# 4203
Data Mining
>>>>>>> origin/main
