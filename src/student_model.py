"""학생 기말 성적(G3) 예측 모델 생성 코드.

실행:  python src/student_model.py

처리 순서
 1) 데이터 읽기·점검        (3, 5장)
 2) 데이터 시각화           (4장)
 3) 학습/평가 데이터 분할    (6장)
 4) 전처리 파이프라인 구성   (7, 8장: 결측치 처리, 원-핫 인코딩, 스케일링)
 5) 여러 알고리즘을 교차검증으로 비교 (6, 7, 8장)
 6) 알고리즘별 GridSearchCV 하이퍼파라미터 튜닝 (7장)
 7) 교차검증 점수가 가장 좋은 모델을 평가 데이터로 최종 평가 (1회)
 8) joblib으로 모델 저장    (4장)
"""
import json
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")  # 화면 없이 그림 파일만 저장
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from student_common import (
    CAT_FEATURES,
    FEATURES,
    FIGURE_DIR,
    METRICS_PATH,
    MODEL_PATH,
    NUM_FEATURES,
    TARGET,
    load_dataset,
)

warnings.filterwarnings("ignore", category=UserWarning)
RANDOM_STATE = 42
TARGET_R2 = 0.8  # 과제 목표 (회귀의 '정확도 80%'를 결정계수 R² 0.8로 해석)


def build_preprocess():
    """숫자형: 중앙값 대치 + 표준화 / 범주형: 최빈값 대치 + 원-핫 인코딩."""
    num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat_pipe = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    return ColumnTransformer(
        [("num", num_pipe, NUM_FEATURES), ("cat", cat_pipe, CAT_FEATURES)]
    )


def make_candidates():
    """(이름 → (모델, 튜닝할 하이퍼파라미터 후보)) 딕셔너리."""
    return {
        "LinearRegression": (LinearRegression(), {}),
        "Ridge": (Ridge(), {"model__alpha": [0.1, 1, 10, 100]}),
        "Lasso": (Lasso(max_iter=10000), {"model__alpha": [0.001, 0.01, 0.1, 1]}),
        "DecisionTree": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {"model__max_depth": [2, 3, 4, 5, 8], "model__min_samples_leaf": [1, 5, 10]},
        ),
        "SVR": (
            SVR(),
            {
                "model__C": [1, 10, 100],
                "model__gamma": ["scale", 0.01, 0.1],
                "model__epsilon": [0.1, 0.5],
            },
        ),
        "RandomForest": (
            RandomForestRegressor(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 300],
                "model__max_depth": [None, 5, 10],
                "model__min_samples_leaf": [1, 3, 5],
            },
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "model__learning_rate": [0.03, 0.1],
                "model__n_estimators": [100, 300],
                "model__max_depth": [2, 3],
            },
        ),
    }


def save_eda_figures(df):
    """보고서에 쓸 데이터 시각화 그림 저장 (그림 속 글자는 영어)."""
    FIGURE_DIR.mkdir(exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.hist(df[TARGET], bins=20, color="#4C72B0", edgecolor="white")
    plt.xlabel("Final grade (G3, 0-20)")
    plt.ylabel("Number of students")
    plt.title("Distribution of final grade")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "01_g3_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.scatter(df["G2"], df[TARGET], alpha=0.5, color="#DD8452")
    plt.xlabel("Second period grade (G2)")
    plt.ylabel("Final grade (G3)")
    plt.title("G2 vs G3")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "02_g2_vs_g3.png", dpi=150)
    plt.close()


def save_result_figures(y_test, predictions, baseline_scores, tuned_scores):
    """예측 결과와 모델 비교 그림 저장."""
    plt.figure(figsize=(5, 5))
    plt.scatter(y_test, predictions, alpha=0.6, color="#55A868")
    plt.plot([0, 20], [0, 20], "r--", label="perfect prediction")
    plt.xlabel("Actual G3")
    plt.ylabel("Predicted G3")
    plt.title("Predicted vs actual (test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "03_pred_vs_actual.png", dpi=150)
    plt.close()

    names = list(baseline_scores)
    xs = range(len(names))
    plt.figure(figsize=(9, 4))
    plt.bar([x - 0.2 for x in xs], [baseline_scores[n] for n in names], 0.4,
            label="default params", color="#8C8C8C")
    plt.bar([x + 0.2 for x in xs], [tuned_scores[n] for n in names], 0.4,
            label="tuned (GridSearchCV)", color="#4C72B0")
    plt.xticks(list(xs), names, rotation=25, ha="right")
    plt.ylabel("5-fold CV R2")
    plt.title("Model comparison (training data only)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "04_model_comparison.png", dpi=150)
    plt.close()


def main():
    # 1) 데이터 읽기·점검 ------------------------------------------------
    df = load_dataset()
    print(f"원본 데이터: {df.shape[0]}행 x {df.shape[1]}열")

    df = df[FEATURES + [TARGET]].copy()
    df[NUM_FEATURES + [TARGET]] = df[NUM_FEATURES + [TARGET]].apply(
        pd.to_numeric, errors="coerce"
    )
    before = len(df)
    df = df.dropna(subset=[TARGET]).drop_duplicates()
    print(f"정답(G3) 결측·중복 제거: {before}행 -> {len(df)}행")
    missing = df.isna().sum()
    missing = missing[missing > 0]
    print("피처별 결측치:", missing.to_dict() if len(missing) else "없음")

    # 2) 시각화 --------------------------------------------------------
    save_eda_figures(df)

    # 3) 학습/평가 분할 (평가 데이터는 마지막에 단 1회만 사용) ----------------
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"학습 {len(X_train)}명 / 평가 {len(X_test)}명")

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = make_candidates()

    # 4~5) 기본 설정으로 알고리즘 비교 -------------------------------------
    print("\n[1단계] 기본 하이퍼파라미터 교차검증 R²")
    baseline_scores = {}
    for name, (estimator, _) in candidates.items():
        pipe = Pipeline([("prep", build_preprocess()), ("model", estimator)])
        score = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2").mean()
        baseline_scores[name] = score
        print(f"  {name:<18} {score:.3f}")

    # 6) 알고리즘별 하이퍼파라미터 튜닝 -------------------------------------
    print("\n[2단계] GridSearchCV 튜닝 후 교차검증 R²")
    tuned_scores, tuned_models, tuned_params = {}, {}, {}
    for name, (estimator, params) in candidates.items():
        pipe = Pipeline([("prep", build_preprocess()), ("model", estimator)])
        grid = GridSearchCV(pipe, params or {}, cv=cv, scoring="r2", n_jobs=-1)
        grid.fit(X_train, y_train)
        tuned_scores[name] = grid.best_score_
        tuned_models[name] = grid.best_estimator_
        tuned_params[name] = grid.best_params_
        print(f"  {name:<18} {grid.best_score_:.3f}  {grid.best_params_}")

    # 7) 교차검증 점수로 최종 모델 선택 -> 평가 데이터로 최종 평가 ---------------
    best_name = max(tuned_scores, key=tuned_scores.get)
    best_model = tuned_models[best_name]
    predictions = best_model.predict(X_test)
    test_r2 = r2_score(y_test, predictions)
    test_rmse = mean_squared_error(y_test, predictions) ** 0.5
    test_mae = mean_absolute_error(y_test, predictions)

    print(f"\n최종 선택 모델: {best_name}")
    print(f"  교차검증 R²: {tuned_scores[best_name]:.3f}")
    print(f"  평가 R²    : {test_r2:.3f}")
    print(f"  평가 RMSE  : {test_rmse:.2f}점 (20점 만점)")
    print(f"  평가 MAE   : {test_mae:.2f}점")
    if test_r2 >= TARGET_R2:
        print(f"  -> 목표 R² {TARGET_R2} 이상 달성")
    else:
        print(f"  -> 목표 R² {TARGET_R2} 미달: 피처 추가·튜닝 범위 확대를 검토하세요.")

    save_result_figures(y_test, predictions, baseline_scores, tuned_scores)

    # 8) 저장 ---------------------------------------------------------
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    metrics = {
        "model_name": best_name,
        "best_params": {k: str(v) for k, v in tuned_params[best_name].items()},
        "cv_r2": round(tuned_scores[best_name], 4),
        "test_r2": round(test_r2, 4),
        "test_rmse": round(test_rmse, 4),
        "test_mae": round(test_mae, 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "all_cv_r2_baseline": {k: round(v, 4) for k, v in baseline_scores.items()},
        "all_cv_r2_tuned": {k: round(v, 4) for k, v in tuned_scores.items()},
    }
    METRICS_PATH.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n모델 저장: {MODEL_PATH}")
    print(f"평가 결과 저장: {METRICS_PATH}")
    print(f"그림 저장: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
