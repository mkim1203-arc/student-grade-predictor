"""기능 3: 성적 위치 및 낙제 위험 분석.

예상 기말 성적을 학습 데이터 전체 학생과 비교해
평균 대비 위치, 학생 중 순위 비율, 낙제 위험 단계를 알려 준다.

단독 실행:  python src/feature3_position.py
"""
from student_common import (
    MAX_SCORE,
    PASS_SCORE,
    TARGET,
    ask_student_profile,
    load_dataset,
    load_metrics,
    load_model,
    predict_g3,
)


def judge_risk(score, rmse):
    """예상 점수와 모델 오차(RMSE)로 낙제 위험 단계를 판정한다."""
    if score < PASS_SCORE:
        return "위험", f"예상 점수가 통과 기준 {PASS_SCORE}점 미만입니다."
    if score - rmse < PASS_SCORE:
        return "주의", f"통과 기준 {PASS_SCORE}점 이상이지만, 오차를 감안하면 기준 아래로 내려갈 수 있습니다."
    return "안정", f"오차를 감안해도 통과 기준 {PASS_SCORE}점을 넘습니다."


def run(model, profile, dataset, metrics):
    g3 = predict_g3(model, profile)
    scores = dataset[TARGET].dropna()
    average = scores.mean()
    higher_than = (scores < g3).mean() * 100
    rmse = metrics.get("test_rmse", 0.0)
    level, reason = judge_risk(g3, rmse)

    print("\n[기능 3] 성적 위치 및 낙제 위험 분석")
    print(f"예상 기말 성적: {g3:.1f}점 / {MAX_SCORE}점")

    diff = g3 - average
    if diff > 0:
        position = f"평균보다 {diff:.1f}점 높음"
    elif diff < 0:
        position = f"평균보다 {-diff:.1f}점 낮음"
    else:
        position = "평균과 같음"
    print(f"평균 대비: {position} (학습 데이터 {len(scores)}명 평균 {average:.1f}점)")
    print(f"위치: 학습 데이터 학생의 약 {higher_than:.0f}%보다 높은 점수")
    print(f"낙제 위험: {level} - {reason}")


def main():
    model = load_model()
    run(model, ask_student_profile(), load_dataset(), load_metrics())


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
