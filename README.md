# 개발/데이터 직군 면접 질문 추천 시스템

TF-IDF + SVM 분류와 코사인 유사도 기반의 면접 질문 추천 시스템

---

## 1. 개요

면접을 준비하는 개발자·데이터 직군 지원자를 위한 **키워드 기반 면접 질문 추천 시스템**입니다. 사용자가 관심 키워드를 입력하면, 해당 키워드가 속하는 직군을 자동 분류한 뒤 가장 관련성 높은 면접 질문을 유사도 순으로 추천합니다.

### 문제 인식

면접 질문은 GitHub, 블로그, 커뮤니티 등 여러 곳에 분산되어 있어 정보 수집에 비효율이 발생합니다. 어떤 질문이 자주 출제되는 "중요한 질문"인지도 판단하기 어렵습니다.

### 방향

- 10개 이상의 GitHub 기술 면접 레포에서 질문 데이터를 수집·통합
- 질문의 빈도와 유사도를 활용하여 중요도를 정량적으로 평가
- 키워드 하나로 직군 분류부터 유사 질문 추천까지 자동화

### 요약

키워드 입력 → TF-IDF 벡터화 → SVM 직군 분류 → 코사인 유사도 기반 상위 N개 질문 추천

---

## 2. 기술 스택

| 구분 | 기술 |
|------|------|
| 언어 | Python 3.11+ |
| NLP 전처리 | KoNLPy (Okt), scikit-learn TfidfVectorizer |
| 분류 모델 | SVM (scikit-learn), RandomForest, XGBoost |
| 유사도 측정 | Cosine Similarity (scikit-learn) |
| 데이터 증강 | MBART 백번역 (HuggingFace Transformers) |
| 최적화 | GridSearchCV, BayesSearchCV (scikit-optimize) |
| 설정 관리 | PyYAML (config.yaml) |

---

## 3. 시스템 파이프라인

1. **데이터 수집** — GitHub 기술 면접 레포 10곳에서 2,906개 질문 수집 (5개 직군)
2. **전처리** — Okt 형태소 분석기로 토큰화 + 불용어 제거
3. **벡터화** — TF-IDF (1,2)-gram 희소 행렬 생성 (2906 × 14483)
4. **데이터 증강** — MBART 백번역 (한→영→한)으로 1,453개 원본 → 2,906개 확장
5. **모델 학습** — SVM (Linear, C=10) 분류기 학습 (정확도 ~83%)
6. **추천** — 키워드 TF-IDF 변환 → SVM 직군 예측 → 해당 직군 내 코사인 유사도 Top-N 반환

### End-to-End 흐름

```
[키워드 입력]
    → Okt 토큰화 → TF-IDF 변환
    → SVM 직군 분류 (5개 카테고리)
    → 해당 직군 질문 필터링
    → 코사인 유사도 계산
    → [상위 N개 면접 질문 추천]
```

---

## 4. 엔지니어링 포인트

### 4.1. TF-IDF 희소 행렬 기반 메모리 최적화

- 14,483차원의 고차원 벡터를 dense 배열로 변환하면 메모리 낭비가 크다
- 전 파이프라인에서 CSR 희소 행렬을 유지하여 cosine_similarity까지 dense 변환 없이 처리
- `max_features` 파라미터로 어휘 수 상한 설정 옵션 추가

### 4.2. MBART 배치 백번역으로 증강 효율 개선

- 원본 코드는 문장을 1개씩 번역하여 GPU 활용률이 낮았다
- padding + truncation을 적용한 배치 처리로 변경하여 처리 속도 향상
- `config.yaml`에서 `batch_size`를 조절하여 GPU 메모리에 맞게 설정 가능

### 4.3. 모듈형 리팩토링 및 설정 외부화

- Jupyter Notebook 3개에 분산되어 있던 코드를 `preprocessing.py`, `model.py`, `main.py`로 분리
- 하드코딩된 경로와 파라미터를 `config.yaml`로 추출하여 환경 의존성 제거
- `print()` 대신 `logging` 라이브러리 적용으로 운영 환경 대응

---

## 5. 카테고리 (5개 직군)

| 인코딩 | 카테고리 |
|---|---|
| 0 | 데이터 분석가 |
| 1 | 데이터 사이언티스트 |
| 2 | 데이터 엔지니어 |
| 3 | 백엔드 |
| 4 | 프론트엔드 |

---

## 6. 폴더 구조

```
├── config.yaml                     # 경로·파라미터 설정
├── requirements.txt                # 의존성
├── src/                            # 메인 소스 코드
│   ├── config.py                   # 설정 로드 + 로깅
│   ├── preprocessing.py            # 전처리 + 백번역 증강
│   ├── model.py                    # SVM 분류 + 유사도 계산
│   └── main.py                     # 실행 파이프라인
├── data/                           # 데이터 파일
├── models/                         # 학습된 모델 (.pkl)
├── modeling/                       # 원본 노트북 (참고용)
└── preprocessing_code/             # 원본 전처리 노트북 (참고용)
```

---

## 사용법

```bash
# 의존성 설치
pip install -r requirements.txt

# 면접 질문 추천 (대화형)
python -m src

# 키워드 지정 실행
python -m src --keyword "LSTM 딥러닝 SVM"

# 모델 재학습
python -m src --train

# 백번역 데이터 증강
python -m src --augment --output augmented_data.xlsx
```

---

## 데이터 출처

GitHub 기술 면접 레포지토리:
[devham76](https://github.com/devham76/tech-interview-study) · [WooVictory](https://github.com/WooVictory/Ready-For-Tech-Interview) · [brave-people](https://github.com/brave-people/brave-tech-interview) · [gyoogle](https://github.com/gyoogle/tech-interview-for-developer) · [4z7l](https://github.com/4z7l/tech_interview.zip) · [JaeYeopHan](https://github.com/JaeYeopHan/Interview_Question_for_Beginner) · [zzsza](https://github.com/zzsza/Datascience-Interview-Questions) · [dhkdn9192](https://github.com/dhkdn9192/data_engineer_career) · [boost-devs](https://github.com/boost-devs/ai-tech-interview) · [WeareSoft](https://github.com/WeareSoft/tech-interview) · [baeharam](https://github.com/baeharam/Must-Know-About-Frontend)
