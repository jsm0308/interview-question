"""전처리 및 백번역 증강 모듈.

주요 기능:
    - Excel / CSV 데이터 로드
    - KoNLPy Okt 기반 한국어 형태소 토큰화
    - 불용어 필터링 및 TF-IDF 벡터화
    - 카테고리 라벨 인코딩 / 디코딩
    - MBART 기반 배치 백번역 증강
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from konlpy.tag import Okt
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

_okt: Okt | None = None


def _get_okt() -> Okt:
    """Okt 형태소 분석기의 싱글턴 인스턴스를 반환한다."""
    global _okt
    if _okt is None:
        logger.info("Okt 형태소 분석기 초기화 중...")
        _okt = Okt()
    return _okt


# ── 데이터 로드 ──────────────────────────────────────────────


def load_interview_data(file_path: str | Path) -> pd.DataFrame:
    """면접 질문 데이터를 로드한다.

    Args:
        file_path: ``.xlsx`` 또는 ``.csv`` 파일 경로.

    Returns:
        ``Question``, ``Category`` 컬럼을 포함하는 DataFrame.

    Raises:
        FileNotFoundError: 파일이 존재하지 않을 때.
        ValueError: 지원하지 않는 파일 확장자일 때.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {path}")

    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"지원하지 않는 파일 형식입니다: {suffix}")

    logger.info("데이터 로드 완료: %s (행=%d, 열=%d)", path.name, *df.shape)
    return df


def load_stopwords(file_path: str | Path) -> list[str]:
    """불용어 목록을 로드한다.

    Args:
        file_path: 불용어 텍스트 파일 경로 (첫 행이 ``불용어`` 헤더).

    Returns:
        불용어 문자열 리스트.

    Raises:
        FileNotFoundError: 파일이 존재하지 않을 때.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"불용어 파일을 찾을 수 없습니다: {path}")

    stop_df = pd.read_csv(path)
    stopwords = stop_df["불용어"].tolist()
    logger.info("불용어 %d개 로드 완료", len(stopwords))
    return stopwords


# ── 토큰화 ──────────────────────────────────────────────────


def okt_tokenize(sentence: str) -> list[str]:
    """Okt 형태소 분석기로 문장을 형태소 단위 토큰 리스트로 변환한다.

    Args:
        sentence: 토큰화할 한국어 문장.

    Returns:
        형태소 토큰 리스트.
    """
    return _get_okt().morphs(sentence)


# ── TF-IDF ──────────────────────────────────────────────────


def build_tfidf_vectorizer(
    documents: np.ndarray | list[str],
    stopwords: list[str],
    *,
    ngram_range: tuple[int, int] = (1, 2),
    max_df: float = 1.0,
    min_df: int = 1,
    lowercase: bool = False,
    max_features: int | None = None,
) -> tuple[TfidfVectorizer, spmatrix]:
    """TF-IDF 벡터라이저를 학습하고 문서를 변환한다.

    희소 행렬(sparse matrix)을 그대로 반환하여 메모리 효율을 유지한다.

    Args:
        documents: 문서(문장) 배열.
        stopwords: 불용어 리스트.
        ngram_range: n-gram 범위.
        max_df: 최대 문서 빈도.
        min_df: 최소 문서 빈도.
        lowercase: 소문자 변환 여부.
        max_features: 최대 피처(어휘) 수. 대용량 데이터 처리 시 제한하여 메모리를 절약할 수 있다.

    Returns:
        ``(vectorizer, tfidf_matrix)`` 튜플.
        ``tfidf_matrix``는 CSR 희소 행렬이다.
    """
    vectorizer = TfidfVectorizer(
        tokenizer=okt_tokenize,
        ngram_range=ngram_range,
        max_df=max_df,
        min_df=min_df,
        stop_words=stopwords,
        lowercase=lowercase,
        max_features=max_features,
    )

    tfidf_matrix: spmatrix = vectorizer.fit_transform(documents)
    logger.info(
        "TF-IDF 벡터화 완료: shape=%s, 비영 원소=%d",
        tfidf_matrix.shape,
        tfidf_matrix.nnz,
    )
    return vectorizer, tfidf_matrix


def transform_tfidf(
    vectorizer: TfidfVectorizer, texts: list[str]
) -> spmatrix:
    """학습된 TF-IDF 벡터라이저로 새로운 텍스트를 변환한다.

    Args:
        vectorizer: ``build_tfidf_vectorizer``로 학습된 벡터라이저.
        texts: 변환할 텍스트 리스트.

    Returns:
        CSR 희소 행렬.
    """
    return vectorizer.transform(texts)


# ── 라벨 인코딩 ────────────────────────────────────────────


def build_label_encoder(
    categories: np.ndarray | list[str],
) -> tuple[LabelEncoder, np.ndarray]:
    """카테고리를 라벨 인코딩한다.

    Args:
        categories: 카테고리 문자열 배열.

    Returns:
        ``(encoder, encoded_labels)`` 튜플.
    """
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(categories)
    logger.info("라벨 인코딩 완료: 클래스=%s", list(encoder.classes_))
    return encoder, encoded


def decode_labels(encoder: LabelEncoder, labels: np.ndarray) -> np.ndarray:
    """인코딩된 라벨을 원래 카테고리 이름으로 디코딩한다.

    Args:
        encoder: 학습된 LabelEncoder.
        labels: 숫자 라벨 배열.

    Returns:
        카테고리 문자열 배열.
    """
    return encoder.inverse_transform(labels)


# ── 백번역 증강 ────────────────────────────────────────────


def load_backtranslation_model(
    model_name: str = "facebook/mbart-large-50-many-to-many-mmt",
) -> tuple[Any, Any]:
    """MBART 백번역 모델과 토크나이저를 로드한다.

    Args:
        model_name: HuggingFace 모델 이름.

    Returns:
        ``(model, tokenizer)`` 튜플.

    Raises:
        RuntimeError: 모델 로드 실패 시.
    """
    try:
        from transformers import (
            MBartForConditionalGeneration,
            MBart50TokenizerFast,
        )
    except ImportError as e:
        raise RuntimeError(
            "transformers 패키지가 설치되어 있지 않습니다. "
            "'pip install transformers torch sentencepiece'를 실행하세요."
        ) from e

    logger.info("백번역 모델 로드 중: %s", model_name)
    tokenizer = MBart50TokenizerFast.from_pretrained(model_name)
    model = MBartForConditionalGeneration.from_pretrained(model_name)
    logger.info("백번역 모델 로드 완료")
    return model, tokenizer


def back_translate_batch(
    sentences: list[str],
    model: Any,
    tokenizer: Any,
    *,
    source_lang: str = "ko_KR",
    pivot_lang: str = "en_XX",
    batch_size: int = 8,
    max_length: int = 128,
) -> list[str]:
    """배치 단위 백번역을 수행한다 (한국어 → 영어 → 한국어).

    원본의 의미를 유지하면서 표현이 달라진 증강 데이터를 생성한다.

    Args:
        sentences: 원본 한국어 문장 리스트.
        model: MBART 모델.
        tokenizer: MBART 토크나이저.
        source_lang: 원본 언어 코드.
        pivot_lang: 중간 번역 언어 코드.
        batch_size: 한 번에 처리할 문장 수.
        max_length: 생성 최대 토큰 길이.

    Returns:
        백번역된 문장 리스트 (입력과 동일한 길이).
    """
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    results: list[str] = []
    total = len(sentences)

    for start in range(0, total, batch_size):
        batch = sentences[start : start + batch_size]
        logger.info(
            "백번역 진행 중: %d/%d (배치 크기=%d)", start + len(batch), total, len(batch)
        )

        # 한국어 → 영어
        tokenizer.src_lang = source_lang
        encoded = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length
        ).to(device)

        with torch.no_grad():
            pivot_ids = model.generate(
                **encoded,
                forced_bos_token_id=tokenizer.lang_code_to_id[pivot_lang],
                max_length=max_length,
            )
        pivot_texts = tokenizer.batch_decode(pivot_ids, skip_special_tokens=True)

        # 영어 → 한국어
        tokenizer.src_lang = pivot_lang
        encoded_pivot = tokenizer(
            pivot_texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length
        ).to(device)

        with torch.no_grad():
            back_ids = model.generate(
                **encoded_pivot,
                forced_bos_token_id=tokenizer.lang_code_to_id[source_lang],
                max_length=max_length,
            )
        back_texts = tokenizer.batch_decode(back_ids, skip_special_tokens=True)

        results.extend(back_texts)

    logger.info("백번역 완료: %d개 문장 처리", len(results))
    return results
