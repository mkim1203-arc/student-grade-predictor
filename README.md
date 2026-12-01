# 학생 기말 성적 예측 서비스

포르투갈 중등학생의 수학 과목 데이터로 기말 성적(G3, 20점 만점)을 예측하는 회귀 모델과,
이를 활용하는 터미널(CLI) 프로그램입니다. (데이터과학과 인공지능 과제)

## 세 가지 기능
1. **기말 성적 예측** - 학생 정보로 예상 점수, 100점 환산, 등급, 오차 범위 출력
2. **목표 점수 달성 시나리오 분석** - 공부 시간·결석 변화 비교, 목표에 필요한 2차 시험 점수 계산
3. **성적 위치 및 낙제 위험 분석** - 학습 데이터 평균·순위 대비 위치, 낙제 위험 단계

## 데이터셋
- UCI Machine Learning Repository, *Student Performance* 데이터셋 (수학 과목 파일 `student-mat.csv`, 395명)
- 출처: P. Cortez and A. Silva, "Using Data Mining to Predict Secondary School Student Performance", 2008
- 다운로드 후 `dataset/student-mat.csv` 위치에 저장 (구분자는 세미콜론 `;`)

## 실행 방법
```bash
pip install -r requirements.txt
python src/student_model.py   # 1) 모델 생성 -> models/student_g3_model.joblib
python src/student_app.py     # 2) 응용 프로그램 실행
```
각 기능은 `python src/feature1_predict.py` 처럼 단독으로도 실행할 수 있습니다.

## 폴더 구조
```
dataset/student-mat.csv        데이터
models/                        저장된 모델(joblib), 평가 결과(metrics.json)
report_figures/                보고서용 그림 (모델 생성 시 자동 저장)
src/student_common.py          경로·입력 도우미·피처 정의
src/student_model.py           모델 생성 코드
src/feature1_predict.py        기능 1
src/feature2_scenario.py       기능 2
src/feature3_position.py       기능 3
src/student_app.py             메뉴 앱 (기능 통합)
```

## 모델링 요약
- 전처리: 결측치 대치, 숫자형 표준화, 범주형 원-핫 인코딩 (ColumnTransformer + Pipeline)
- 비교 알고리즘: 선형회귀, Ridge, Lasso, 의사결정트리, SVR, 랜덤 포레스트, 그레이디언트 부스팅
- 튜닝: 5-겹 교차검증 GridSearchCV, 교차검증 R²가 가장 높은 모델 선택
- 평가: 학습/평가 8:2 분할, 평가 데이터는 마지막에 1회만 사용 (R², RMSE, MAE)
