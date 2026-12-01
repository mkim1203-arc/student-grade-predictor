"""공통 모듈: 경로 설정, 사용자 입력 도우미, 모델·데이터 불러오기, 점수 변환.

모델 생성 코드(student_model.py)와 응용 SW(student_app.py, feature*.py)가
같은 피처 목록을 쓰도록 이 파일에서 한 번만 정의한다.
"""
import json
import math
from pathlib import Path

import joblib
import pandas as pd

# ---------------------------------------------------------------- 경로
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "student-mat.csv"
MODEL_PATH = BASE_DIR / "models" / "student_g3_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
FIGURE_DIR = BASE_DIR / "report_figures"

# ---------------------------------------------------------------- 피처 정의
TARGET = "G3"  # 기말 성적 (0~20점)
NUM_FEATURES = ["age", "Medu", "studytime", "failures", "absences", "goout", "G1", "G2"]
CAT_FEATURES = ["schoolsup", "famsup", "paid", "higher"]
FEATURES = NUM_FEATURES + CAT_FEATURES

MAX_SCORE = 20   # 데이터셋의 성적 만점
PASS_SCORE = 10  # 데이터셋 출처(포르투갈)의 통과 기준: 20점 만점에 10점

STUDYTIME_LABELS = {
    1: "주 2시간 미만",
    2: "주 2~5시간",
    3: "주 5~10시간",
    4: "주 10시간 초과",
}

# (키, 질문 문구, 최솟값, 최댓값)
NUMERIC_QUESTIONS = [
    ("age", "나이 (만, 15~22): ", 15, 22),
    ("Medu", "어머니 학력 (0=없음, 1=초등, 2=중학, 3=고등, 4=대학 이상): ", 0, 4),
    ("studytime", "주간 공부 시간 (1=2시간 미만, 2=2~5시간, 3=5~10시간, 4=10시간 초과): ", 1, 4),
    ("failures", "과거 낙제 횟수 (0~3, 3은 3회 이상): ", 0, 3),
    ("absences", "결석 횟수 (0~75): ", 0, 75),
    ("goout", "친구와 노는 빈도 (1=매우 적음 ~ 5=매우 많음): ", 1, 5),
    ("G1", "1차 시험 점수 (0~20): ", 0, 20),
    ("G2", "2차 시험 점수 (0~20): ", 0, 20),
]
YES_NO_QUESTIONS = [
    ("schoolsup", "학교의 추가 학습 지원을 받나요? (y/n): "),
    ("famsup", "가족의 학습 지원을 받나요? (y/n): "),
    ("paid", "수학 과외(유료 수업)를 받나요? (y/n): "),
    ("higher", "대학 진학을 희망하나요? (y/n): "),
]


# ---------------------------------------------------------------- 불러오기
def load_dataset():
    """student-mat.csv를 읽어 DataFrame으로 반환한다 (구분자는 세미콜론)."""
    if not DATASET_PATH.is_file():
        raise SystemExit(
            f"데이터 파일이 없습니다: {DATASET_PATH}\n"
            "README.md의 안내대로 student-mat.csv를 dataset 폴더에 넣어 주세요."
        )
    df = pd.read_csv(DATASET_PATH, sep=";")
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise SystemExit(f"데이터에 필요한 열이 없습니다: {missing}")
    return df


def load_model():
    """학습된 모델(joblib)을 불러온다."""
    if not MODEL_PATH.is_file():
        raise SystemExit(
            f"모델 파일이 없습니다: {MODEL_PATH}\n"
            "먼저 `python src/student_model.py`를 실행하여 모델을 생성해 주세요."
        )
    return joblib.load(MODEL_PATH)


def load_metrics():
    """모델 평가 결과(metrics.json)를 불러온다. 없으면 빈 딕셔너리."""
    if METRICS_PATH.is_file():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


# ---------------------------------------------------------------- 입력
def read_number(prompt, minimum, maximum, integer=True):
    """범위 안의 숫자를 입력받을 때까지 반복해서 묻는다."""
    while True:
        try:
            value = float(input(prompt))
        except ValueError:
            print("숫자를 입력해 주세요.")
            continue
        if not math.isfinite(value) or not minimum <= value <= maximum:
            print(f"{minimum}부터 {maximum}까지의 숫자를 입력해 주세요.")
        elif integer and not value.is_integer():
            print("정수를 입력해 주세요.")
        else:
            return int(value) if integer else value


def read_yes_no(prompt):
    """y/n 입력을 받아 데이터셋과 같은 'yes' / 'no' 문자열로 반환한다."""
    while True:
        answer = input(prompt).strip().lower()
        if answer in ("y", "yes", "예", "네"):
            return "yes"
        if answer in ("n", "no", "아니오", "아니요"):
            return "no"
        print("y 또는 n으로 입력해 주세요.")


def ask_student_profile():
    """학생 정보를 입력받아 딕셔너리(피처 이름 → 값)로 반환한다."""
    print("\n학생 정보를 입력해 주세요.")
    profile = {}
    for key, question, low, high in NUMERIC_QUESTIONS:
        profile[key] = read_number(question, low, high)
    for key, question in YES_NO_QUESTIONS:
        profile[key] = read_yes_no(question)
    return profile


# ---------------------------------------------------------------- 예측·변환
def predict_g3(model, profile):
    """학생 정보로 기말 성적(G3)을 예측한다. 결과는 0~20점으로 제한한다."""
    row = pd.DataFrame([profile])[FEATURES]  # 학습 때와 같은 열 순서·이름
    predicted = float(model.predict(row)[0])
    return min(max(predicted, 0.0), float(MAX_SCORE))


def to_percent(score):
    """20점 만점 점수를 100점 만점으로 환산한다."""
    return score / MAX_SCORE * 100


def to_grade(score):
    """100점 환산 점수의 참고용 등급 (A~F)."""
    percent = to_percent(score)
    if percent >= 90:
        return "A"
    if percent >= 80:
        return "B"
    if percent >= 70:
        return "C"
    if percent >= 60:
        return "D"
    return "F"
