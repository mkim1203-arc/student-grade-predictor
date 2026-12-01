"""기능 1: 기말 성적 예측.

학생 정보를 입력하면 기말 성적(20점 만점)을 예측하고,
100점 환산 점수와 참고용 등급, 모델의 평균 오차 범위를 보여 준다.

단독 실행:  python src/feature1_predict.py
"""
from student_common import (
    MAX_SCORE,
    ask_student_profile,
    load_metrics,
    load_model,
    predict_g3,
    to_grade,
    to_percent,
)


def run(model, profile, metrics):
    g3 = predict_g3(model, profile)

    print("\n[기능 1] 기말 성적 예측")
    print(f"예상 기말 성적: {g3:.1f}점 / {MAX_SCORE}점")
    print(f"100점 환산: {to_percent(g3):.1f}점 (참고용 등급 {to_grade(g3)})")

    rmse = metrics.get("test_rmse")
    if rmse is not None:
        low = max(g3 - rmse, 0)
        high = min(g3 + rmse, MAX_SCORE)
        print(f"모델의 평균 오차(RMSE) ±{rmse:.2f}점 -> 실제 점수는 약 {low:.1f}~{high:.1f}점일 수 있습니다.")


def main():
    model = load_model()
    run(model, ask_student_profile(), load_metrics())


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
