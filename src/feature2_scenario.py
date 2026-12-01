"""기능 2: 목표 점수 달성 시나리오 분석.

1) 공부 시간·결석 횟수를 바꿨을 때 예상 기말 성적이 어떻게 달라지는지 비교하고,
2) 목표 기말 점수를 얻으려면 2차 시험(G2)에서 최소 몇 점이 필요한지 찾아 준다.

주의: 모델이 데이터에서 찾은 '연관성'에 기반한 참고용 결과이며,
공부 시간을 늘리면 반드시 그만큼 오른다는 인과관계를 뜻하지 않는다.

단독 실행:  python src/feature2_scenario.py
"""
from student_common import (
    MAX_SCORE,
    STUDYTIME_LABELS,
    ask_student_profile,
    load_model,
    predict_g3,
    read_number,
)


def build_scenarios(profile):
    """현재 상태를 기준으로 '무엇이 달라지면?' 시나리오 목록을 만든다."""
    scenarios = []
    for level, label in STUDYTIME_LABELS.items():
        if level != profile["studytime"]:
            scenarios.append((f"공부 시간 {label}", dict(profile, studytime=level)))

    if profile["absences"] > 0:
        scenarios.append(("결석 절반으로 줄이기", dict(profile, absences=profile["absences"] // 2)))
        scenarios.append(("결석 0회", dict(profile, absences=0)))

    scenarios.append(("공부 시간 주 10시간 초과 + 결석 0회", dict(profile, studytime=4, absences=0)))
    return scenarios


def find_required_g2(model, profile, target):
    """목표 점수를 예측값으로 얻는 최소 G2 점수를 찾는다. 없으면 None."""
    for g2 in range(0, MAX_SCORE + 1):
        if predict_g3(model, dict(profile, G2=g2)) >= target:
            return g2
    return None


def format_change(diff):
    return "변화 없음" if abs(diff) < 0.05 else f"{diff:+.1f}점"


def run(model, profile):
    current = predict_g3(model, profile)
    target = read_number(
        f"\n목표 기말 점수 (0~{MAX_SCORE}점): ", 0, MAX_SCORE, integer=False
    )

    print("\n[기능 2] 목표 점수 달성 시나리오 분석")
    print(f"현재 상태 예상 기말 성적: {current:.1f}점 (목표 {target:g}점)")

    print("\n(1) 생활 습관을 바꾸면?")
    changes = []
    for name, scenario in build_scenarios(profile):
        diff = predict_g3(model, scenario) - current
        changes.append(diff)
        print(f"- {name}: {predict_g3(model, scenario):.1f}점 ({format_change(diff)})")
    if all(abs(diff) < 0.5 for diff in changes):
        print("  -> 이 모델에서는 공부 시간·결석의 영향이 작고, 시험 점수의 영향이 큽니다.")

    print("\n(2) 목표 달성에 필요한 2차 시험 점수")
    if current >= target:
        print(f"현재 상태에서도 목표 {target:g}점에 도달할 것으로 예상됩니다.")
    else:
        required = find_required_g2(model, profile, target)
        if required is None:
            print(f"2차 시험을 만점({MAX_SCORE}점) 받아도 예상 점수가 목표에 못 미칩니다. 목표를 조정해 보세요.")
        else:
            print(f"2차 시험 {required}점 이상이면 예상 기말 성적이 목표 {target:g}점에 도달합니다 "
                  f"(현재 입력 {profile['G2']}점).")
    print("\n※ 데이터 속 연관성에 기반한 참고용 예측이며, 인과관계를 보장하지 않습니다.")


def main():
    model = load_model()
    run(model, ask_student_profile())


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
