# import os
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import f1_score, accuracy_score, make_scorer
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.base import clone
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.neighbors import LocalOutlierFactor

from sklearn.model_selection import cross_validate

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

STUDENT_ID = "s4775476"

TRAIN_CSV = "train.csv"
TEST_CSV = "test_data.csv"
RESULT_FILENAME = f"{STUDENT_ID}.infs4203"
MODEL_OUT = f"{STUDENT_ID}_final_model.pkl"


def load_data():
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    y = train.pop("Target (Col44)")
    X = train

    print(f"Target distribution :\n{y.value_counts(normalize=True).round(3)}")
    print(
        f"Feature columns     : {len(X.columns)} "
        f"({X.select_dtypes(include=['float64', 'int64']).shape[1]} numeric, "
        f"{X.select_dtypes(include=['object']).shape[1]} categorical)"
    )
    print("First few feature names:", list(X.columns[:10]))
    print("Last few feature names :", list(X.columns[-10:]))
    return X, y, test


def build_preprocessor(X):
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    num_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preproc = ColumnTransformer(
        [("num", num_pipeline, num_cols), ("cat", cat_pipeline, cat_cols)]
    )
    return preproc


def compare_models_cv(X, y, preproc):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scorer = make_scorer(f1_score)

    models = {
        "DecisionTree": Pipeline(
            [
                ("preproc", preproc),
                ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("preproc", preproc),
                (
                    "clf",
                    RandomForestClassifier(
                        random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced"
                    ),
                ),
            ]
        ),
        "kNN": Pipeline([("preproc", preproc), ("clf", KNeighborsClassifier())]),
        "NaiveBayes": Pipeline([("preproc", preproc), ("clf", GaussianNB())]),
    }

    results = {}
    for name, pipe in models.items():
        scores = cross_val_score(pipe, X, y, cv=cv, scoring=scorer, n_jobs=-1)
        results[name] = (scores.mean(), scores.std())
        print(f"{name:<12} F1 = {scores.mean():.3f} ± {scores.std():.3f}")
    return results


def filter_anomalies(X, y):
    num = X.select_dtypes(include=[np.number]).copy()
    num = num.fillna(num.median())

    scaler = StandardScaler()
    num_scaled = scaler.fit_transform(num)

    iso = IsolationForest(random_state=RANDOM_STATE, contamination=0.02)
    mask_iso = iso.fit_predict(num_scaled) == 1

    try:
        db = DBSCAN(eps=1.5, min_samples=5)
        mask_db = db.fit_predict(num_scaled) != -1
    except Exception:
        mask_db = np.ones(len(X), dtype=bool)

    # LOF (local density)
    lof = LocalOutlierFactor(n_neighbors=20, contamination=0.02)
    mask_lof = lof.fit_predict(num_scaled) == 1

    # Majority vote across detectors
    combined = (mask_iso.astype(int) + mask_db.astype(int) + mask_lof.astype(int)) >= 2
    Xf, yf = X[combined], y[combined]

    print(f"IsolationForest removed {np.sum(~mask_iso)}")
    print(f"DBSCAN removed {np.sum(~mask_db)}")
    print(f"LOF removed {np.sum(~mask_lof)}")
    print(
        f"Filtered {len(X) - len(Xf)} anomalies ({100 * (1 - len(Xf) / len(X)):.1f}%)"
    )

    return Xf, yf


def quick_rf_cv_f1(X, y, preproc):
    pipe = Pipeline(
        [
            ("preproc", preproc),
            (
                "clf",
                RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    n_estimators=200,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    f1 = cross_val_score(
        pipe, X, y, cv=cv, scoring=make_scorer(f1_score), n_jobs=-1
    ).mean()
    return f1


def tune_random_forest(X, y, preproc):
    rf_pipe = Pipeline(
        [
            ("preproc", preproc),
            (
                "clf",
                RandomForestClassifier(
                    random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced"
                ),
            ),
        ]
    )
    param_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [None, 10, 20],
        "clf__min_samples_split": [2, 5],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", "log2", None],
        "clf__class_weight": [None, "balanced"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(rf_pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1, verbose=1)
    grid.fit(X, y)
    print("RF best params:", grid.best_params_)
    print("RF best CV F1:", grid.best_score_)
    return grid.best_estimator_, grid.best_score_


def train_final_and_predict(best_pipe, X, y, X_test):
    # Fit on full training data
    best_pipe.fit(X, y)
    # Save model
    joblib.dump(best_pipe, MODEL_OUT)
    print(f"Saved final model to {MODEL_OUT}")
    # Predict on test
    preds = best_pipe.predict(X_test)
    preds = preds.astype(int)
    return preds


def write_result_file(preds, X, y, cv_f1, cv_acc):
    # preds: np.array length 2713
    lines = []
    for p in preds:
        lines.append(f"{int(p)},")
    lines.append(f"{cv_acc:.3f},{cv_f1:.3f},")  # final row
    with open(RESULT_FILENAME, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote result file: {RESULT_FILENAME}")


def main():
    X, y, X_test = load_data()
    print("Loaded data shapes:", X.shape, y.shape, X_test.shape)

    preproc = build_preprocessor(X)

    # model comparison (CV)
    print("\nModel comparison (5-fold CV, F1)")
    _ = compare_models_cv(X, y, preproc)

    print("\nApplying anomaly filtering (IsolationForest + DBSCAN + LOF)...")
    Xf, yf = filter_anomalies(X, y)
    print("Class distribution after filtering:")
    print(yf.value_counts(normalize=True).round(3))

    # Choose dataset
    base_rf_f1 = quick_rf_cv_f1(X, y, preproc)
    filt_rf_f1 = quick_rf_cv_f1(Xf, yf, preproc)
    print(f"\nBaseline F1: {base_rf_f1:.3f} vs Filtered F1: {filt_rf_f1:.3f}")

    use_filtered = filt_rf_f1 > base_rf_f1 + 0.01
    if use_filtered:
        X_use, y_use = Xf, yf
        print("use FILTERED for tuning.")
    else:
        X_use, y_use = X, y
        print("use BASELINE for tuning.")

    # Fine Tune RandomForest
    best_rf_pipe, best_rf_f1 = tune_random_forest(X_use, y_use, preproc)
    # Save model for chosen dataset only
    chosen_name = (
        f"{STUDENT_ID}_final_model_filtered.pkl"
        if use_filtered
        else f"{STUDENT_ID}_final_model_baseline.pkl"
    )
    joblib.dump(best_rf_pipe, chosen_name)
    print(f"Saved tuned model: {chosen_name}")

    # Evaluate final model with CV:  accuracy & f1
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        best_rf_pipe,
        X_use,
        y_use,
        cv=cv,
        scoring={"f1": make_scorer(f1_score), "acc": make_scorer(accuracy_score)},
        n_jobs=-1,
    )
    cv_f1_mean, cv_acc_mean = scores["test_f1"].mean(), scores["test_acc"].mean()
    print(f"Final 3-fold CV; Acc: {cv_acc_mean:.3f}, F1: {cv_f1_mean:.3f}")

    # make predict and output
    preds = train_final_and_predict(best_rf_pipe, X_use, y_use, X_test)
    write_result_file(preds, X_use, y_use, cv_f1_mean, cv_acc_mean)


if __name__ == "__main__":
    main()
