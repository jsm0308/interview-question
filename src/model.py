"""분류 모델 및 코사인 유사도 계산 모듈.

주요 기능:
    - SVM 모델 학습 / 저장 / 로드
    - 키워드 카테고리 예측
    - 코사인 유사도 기반 유사 질문 추출
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import SVC

logger = logging.getLogger(__name__)


# ── 모델 학습 ──────────────────────────────────────────────


def train_svm(
    X: spmatrix | np.ndarray,
    y: np.ndarray,
    *,
    kernel: str = "linear",
    C: float = 10.0,
    random_state: int = 42,
    grid_search: bool = False,
    param_grid: dict[str, list[Any]] | None = None,
) -> SVC:
    """SVM 분류 모델을 학습한다.

    Args:
        X: TF-IDF 특성 행렬 (희소 행렬 또는 ndarray).
        y: 라벨 배열 (1-D).
        kernel: SVM 커널 종류.
        C: 정규화 파라미터.
        random_state: 재현성을 위한 시드.
        grid_search: ``True``이면 그리드서치를 수행한다.
        param_grid: 그리드서치용 하이퍼파라미터 딕셔너리.

    Returns:
        학습된 SVC 모델.
    """
    y = np.ravel(y)

    if grid_search:
        if param_grid is None:
            param_grid = {"C": [0.01, 0.1, 1, 10, 100]}
        logger.info("그리드서치 시작: param_grid=%s", param_grid)
        gs = GridSearchCV(
            SVC(kernel=kernel, random_state=random_state),
            param_grid,
            cv=5,
            scoring="accuracy",
            n_jobs=-1,
            verbose=1,
        )
        gs.fit(X, y)
        logger.info("최적 파라미터: %s (정확도=%.4f)", gs.best_params_, gs.best_score_)
        return gs.best_estimator_

    svm = SVC(kernel=kernel, C=C, random_state=random_state)
    svm.fit(X, y)
    logger.info("SVM 학습 완료: kernel=%s, C=%s", kernel, C)
    return svm


def evaluate_model(
    model: SVC,
    X_test: spmatrix | np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    """모델 성능을 평가한다.

    Args:
        model: 학습된 분류 모델.
        X_test: 테스트 특성 행렬.
        y_test: 테스트 라벨.

    Returns:
        ``accuracy``, ``precision``, ``recall``, ``f1`` 키를 갖는 딕셔너리.
    """
    y_test = np.ravel(y_test)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }
    logger.info(
        "평가 결과: accuracy=%.4f, precision=%.4f, recall=%.4f, f1=%.4f",
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
    )
    return metrics


# ── 모델 저장 / 로드 ──────────────────────────────────────


def save_model(model: Any, file_path: str | Path) -> None:
    """모델을 pickle 파일로 저장한다.

    Args:
        model: 저장할 모델 객체.
        file_path: 저장 경로.
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info("모델 저장 완료: %s", path)


def load_model(file_path: str | Path) -> Any:
    """pickle 파일에서 모델을 로드한다.

    Args:
        file_path: 모델 파일 경로.

    Returns:
        로드된 모델 객체.

    Raises:
        FileNotFoundError: 모델 파일이 존재하지 않을 때.
        RuntimeError: 모델 로드 중 오류 발생 시.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {path}")

    try:
        with open(path, "rb") as f:
            model = pickle.load(f)
        logger.info("모델 로드 완료: %s", path)
        return model
    except Exception as e:
        raise RuntimeError(f"모델 로드 실패: {path}") from e


# ── 카테고리 예측 ──────────────────────────────────────────


def predict_category(
    model: SVC,
    tfidf_vector: spmatrix | np.ndarray,
) -> np.ndarray:
    """TF-IDF 벡터에 대해 카테고리를 예측한다.

    Args:
        model: 학습된 SVM 모델.
        tfidf_vector: 예측 대상 TF-IDF 벡터 (희소 행렬 가능).

    Returns:
        예측된 카테고리 라벨 배열.
    """
    prediction = model.predict(tfidf_vector)
    logger.info("카테고리 예측 결과: %s", prediction)
    return prediction


# ── 코사인 유사도 ──────────────────────────────────────────


def compute_similarity(
    query_vector: spmatrix | np.ndarray,
    corpus_vectors: spmatrix | np.ndarray,
) -> np.ndarray:
    """쿼리 벡터와 코퍼스 벡터 간 코사인 유사도를 계산한다.

    희소 행렬을 직접 연산하여 메모리 사용을 최소화한다.

    Args:
        query_vector: 쿼리 TF-IDF 벡터 (1×N).
        corpus_vectors: 코퍼스 TF-IDF 행렬 (M×N).

    Returns:
        길이 M의 유사도 배열.
    """
    sim = cosine_similarity(query_vector, corpus_vectors).flatten()
    return sim


def get_top_similar_questions(
    similarity_scores: np.ndarray,
    questions: pd.Series | np.ndarray,
    top_n: int = 10,
) -> pd.DataFrame:
    """유사도가 높은 상위 N개 질문을 반환한다.

    Args:
        similarity_scores: 코사인 유사도 배열.
        questions: 질문 텍스트 시리즈 또는 배열 (similarity_scores와 인덱스 매핑).
        top_n: 반환할 질문 수.

    Returns:
        ``rank``, ``question``, ``similarity`` 컬럼을 포함하는 DataFrame.
    """
    sorted_indices = np.argsort(similarity_scores)[::-1][:top_n]

    results = pd.DataFrame(
        {
            "rank": range(1, top_n + 1),
            "question": [questions.iloc[idx] if hasattr(questions, "iloc") else questions[idx] for idx in sorted_indices],
            "similarity": [similarity_scores[idx] for idx in sorted_indices],
        }
    )
    return results


def filter_by_category(
    tfidf_matrix: spmatrix,
    encoded_labels: np.ndarray,
    target_label: int,
) -> tuple[spmatrix, np.ndarray]:
    """특정 카테고리에 해당하는 데이터만 필터링한다.

    Args:
        tfidf_matrix: 전체 TF-IDF 행렬.
        encoded_labels: 인코딩된 카테고리 라벨 배열.
        target_label: 필터링할 카테고리 라벨 (정수).

    Returns:
        ``(filtered_matrix, indices)`` 튜플.
        ``indices``는 원본 행렬에서의 인덱스 배열.
    """
    indices = np.where(encoded_labels == target_label)[0]
    filtered_matrix = tfidf_matrix[indices]
    logger.info(
        "카테고리 %d 필터링: %d개 질문 추출 (인덱스 %d~%d)",
        target_label,
        len(indices),
        indices[0] if len(indices) > 0 else -1,
        indices[-1] if len(indices) > 0 else -1,
    )
    return filtered_matrix, indices
