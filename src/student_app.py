"""학생 성적 예측 서비스 (터미널 CLI).

실행:  python src/student_app.py
(먼저 python src/student_model.py 로 모델을 만들어 두어야 한다.)

학생 정보를 한 번 입력하면 세 가지 기능을 골라서 쓸 수 있다.
  1) 기말 성적 예측
  2) 목표 점수 달성 시나리오 분석
  3) 성적 위치 및 낙제 위험 분석
"""
import feature1_predict
import feature2_scenario
import feature3_position
from student_common import (
    ask_student_profile,
    load_dataset,
    load_metrics,
    load_model,
    read_number,
)

MENU = """
===== 학생 성적 예측 서비스 =====
1. 기말 성적 예측
2. 목표 점수 달성 시나리오 분석
3. 성적 위치 및 낙제 위험 분석
4. 학생 정보 다시 입력
0. 종료
"""


def main():
    model = load_model()
    dataset = load_dataset()
    metrics = load_metrics()

    print("<학생 기말 성적 예측 서비스>")
    print("학습 데이터는 포르투갈 중등학생의 수학 과목 성적(20점 만점)입니다.")
    print("다른 학교·과목·점수 체계에는 맞지 않을 수 있는 참고용 예측입니다.")
    if metrics:
        print(f"모델: {metrics['model_name']} (평가 R² {metrics['test_r2']:.2f}, "
              f"평균 오차 ±{metrics['test_rmse']:.2f}점)")

    profile = ask_student_profile()
    while True:
        print(MENU)
        choice = read_number("메뉴 번호: ", 0, 4)
        if choice == 0:
            print("프로그램을 종료합니다.")
            break
        if choice == 1:
            feature1_predict.run(model, profile, metrics)
        elif choice == 2:
            feature2_scenario.run(model, profile)
        elif choice == 3:
            feature3_position.run(model, profile, dataset, metrics)
        else:
            profile = ask_student_profile()


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
