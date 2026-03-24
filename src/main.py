"""면접 질문 추천 시스템 실행 파이프라인.

사용법::

    # 대화형 모드 (키워드 직접 입력)
    python -m src.main

    # 명령행에서 키워드 지정
    python -m src.main --keyword "LSTM 딥러닝 SVM"

    # 백번역 증강 실행
    python -m src.main --augment --output augmented_output.xlsx

    # 모델 재학습
    python -m src.main --train
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path, setup_logging
from src.model import (
    compute_similarity,
    evaluate_model,
    filter_by_category,
    get_top_similar_questions,
    load_model,
    predict_category,
    save_model,
    train_svm,
)
from src.preprocessing import (
    back_translate_batch,
    build_label_encoder,
    build_tfidf_vectorizer,
    decode_labels,
    load_backtranslation_model,
    load_interview_data,
    load_stopwords,
    transform_tfidf,
)

logger = logging.getLogger(__name__)


# ── 추천 파이프라인 ────────────────────────────────────────


def recommend(keyword: str, config: dict | None = None) -> pd.DataFrame:
    """키워드를 입력받아 유사 면접 질문을 추천한다.

    전체 파이프라인:
        1. 면접 데이터 로드 및 TF-IDF 벡터화
        2. 키워드를 TF-IDF로 변환
        3. SVM 모델로 카테고리 예측
        4. 해당 카테고리 질문만 필터링
        5. 코사인 유사도 기반 상위 N개 질문 반환

    Args:
        keyword: 사용자 입력 키워드 문자열.
        config: 설정 딕셔너리. ``None``이면 기본 설정 파일을 로드한다.

    Returns:
        ``rank``, ``question``, ``similarity`` 컬럼을 포함하는 DataFrame.
    """
    if config is None:
        config = load_config()

    paths = config["paths"]
    tfidf_cfg = config["preprocessing"]["tfidf"]
    top_n = config["model"]["top_n"]

    # 1. 데이터 로드
    logger.info("=" * 60)
    logger.info("면접 질문 추천 파이프라인 시작")
    logger.info("=" * 60)

    interview_df = load_interview_data(resolve_path(paths["interview_data"]))
    stopwords = load_stopwords(resolve_path(paths["stopwords"]))
    questions = interview_df["Question"].values.astype(str)

    # 2. TF-IDF 벡터화
    vectorizer, tfidf_matrix = build_tfidf_vectorizer(
        questions,
        stopwords,
        ngram_range=tuple(tfidf_cfg["ngram_range"]),
        max_df=tfidf_cfg["max_df"],
        min_df=tfidf_cfg["min_df"],
        lowercase=tfidf_cfg["lowercase"],
        max_features=tfidf_cfg.get("max_features"),
    )

    # 3. 라벨 인코딩
    encoder, encoded_labels = build_label_encoder(interview_df["Category"].values)

    # 4. 키워드 TF-IDF 변환
    keyword_vector = transform_tfidf(vectorizer, [str(keyword)])
    logger.info("키워드 TF-IDF 변환 완료: '%s'", keyword)

    # 5. SVM 모델로 카테고리 예측
    svm_model = load_model(resolve_path(paths["svm_model"]))
    predicted_label = predict_category(svm_model, keyword_vector)
    predicted_category = decode_labels(encoder, predicted_label)[0]
    logger.info("예측된 카테고리: %s (라벨=%d)", predicted_category, predicted_label[0])

    # 6. 해당 카테고리 필터링
    original_count = config["preprocessing"]["original_data_count"]
    original_labels = encoded_labels[:original_count]
    original_tfidf = tfidf_matrix[:original_count]
    original_questions = interview_df["Question"].iloc[:original_count]

    category_tfidf, category_indices = filter_by_category(
        original_tfidf, original_labels, int(predicted_label[0])
    )

    # 7. 코사인 유사도 계산
    similarity_scores = compute_similarity(keyword_vector, category_tfidf)
    category_questions = original_questions.iloc[category_indices].reset_index(drop=True)

    # 8. 상위 N개 추천
    results = get_top_similar_questions(similarity_scores, category_questions, top_n=top_n)
    results["category"] = predicted_category

    logger.info("추천 완료: %d개 질문 반환", len(results))
    return results


# ── 학습 파이프라인 ────────────────────────────────────────


def train_pipeline(config: dict | None = None) -> None:
    """모델을 재학습하고 저장한다.

    Args:
        config: 설정 딕셔너리.
    """
    if config is None:
        config = load_config()

    paths = config["paths"]
    tfidf_cfg = config["preprocessing"]["tfidf"]
    svm_cfg = config["model"]["svm"]

    logger.info("=" * 60)
    logger.info("모델 학습 파이프라인 시작")
    logger.info("=" * 60)

    interview_df = load_interview_data(resolve_path(paths["interview_data"]))
    stopwords = load_stopwords(resolve_path(paths["stopwords"]))
    questions = interview_df["Question"].values.astype(str)

    _, tfidf_matrix = build_tfidf_vectorizer(
        questions,
        stopwords,
        ngram_range=tuple(tfidf_cfg["ngram_range"]),
        max_df=tfidf_cfg["max_df"],
        min_df=tfidf_cfg["min_df"],
        lowercase=tfidf_cfg["lowercase"],
        max_features=tfidf_cfg.get("max_features"),
    )

    _, encoded_labels = build_label_encoder(interview_df["Category"].values)

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        tfidf_matrix, encoded_labels, test_size=0.2, random_state=42
    )

    svm = train_svm(
        X_train,
        y_train,
        kernel=svm_cfg["kernel"],
        C=svm_cfg["C"],
        random_state=svm_cfg["random_state"],
    )

    metrics = evaluate_model(svm, X_test, y_test)
    logger.info("테스트 성능: %s", metrics)

    model_path = resolve_path(paths["svm_model"])
    save_model(svm, model_path)
    logger.info("학습 파이프라인 완료")


# ── 백번역 증강 파이프라인 ────────────────────────────────


def augment_pipeline(
    output_path: str = "augmented_output.xlsx",
    config: dict | None = None,
) -> None:
    """면접 질문 데이터에 백번역 증강을 적용한다.

    Args:
        output_path: 증강 결과 저장 경로.
        config: 설정 딕셔너리.
    """
    if config is None:
        config = load_config()

    paths = config["paths"]
    bt_cfg = config["back_translation"]

    logger.info("=" * 60)
    logger.info("백번역 증강 파이프라인 시작")
    logger.info("=" * 60)

    interview_df = load_interview_data(resolve_path(paths["interview_data"]))

    original_count = config["preprocessing"]["original_data_count"]
    original_df = interview_df.iloc[:original_count].copy()
    sentences = original_df["Question"].tolist()

    model, tokenizer = load_backtranslation_model(bt_cfg["model_name"])
    augmented = back_translate_batch(
        sentences,
        model,
        tokenizer,
        source_lang=bt_cfg["source_lang"],
        pivot_lang=bt_cfg["pivot_lang"],
        batch_size=bt_cfg["batch_size"],
        max_length=bt_cfg["max_length"],
    )

    augmented_df = original_df.copy()
    augmented_df["Question"] = augmented
    result_df = pd.concat([interview_df, augmented_df], ignore_index=True)

    output = resolve_path(output_path)
    result_df.to_excel(output, index=False)
    logger.info("증강 데이터 저장 완료: %s (총 %d행)", output, len(result_df))


# ── CLI ────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """명령행 인자를 파싱한다."""
    parser = argparse.ArgumentParser(
        description="면접 질문 추천 시스템",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--keyword", "-k",
        type=str,
        default=None,
        help="검색 키워드 (미지정 시 대화형 입력)",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="SVM 모델 재학습",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="백번역 데이터 증강 실행",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="augmented_output.xlsx",
        help="증강 결과 저장 파일명 (기본값: augmented_output.xlsx)",
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="설정 파일 경로 (기본값: config.yaml)",
    )
    parser.add_argument(
        "--top-n", "-n",
        type=int,
        default=None,
        help="추천할 질문 수 (기본값: config.yaml의 top_n)",
    )
    return parser.parse_args()


def main() -> None:
    """메인 엔트리포인트."""
    args = parse_args()
    config = load_config(args.config)
    setup_logging(config)

    if args.top_n is not None:
        config["model"]["top_n"] = args.top_n

    if args.train:
        train_pipeline(config)
        return

    if args.augment:
        augment_pipeline(args.output, config)
        return

    keyword = args.keyword
    if keyword is None:
        keyword = input("궁금하신 분야의 키워드를 입력해주세요: ")

    logger.info("입력 키워드: '%s'", keyword)

    results = recommend(keyword, config)

    print("\n" + "=" * 60)
    print(f"  분야: {results['category'].iloc[0]}")
    print(f"  키워드: {keyword}")
    print("=" * 60)
    for _, row in results.iterrows():
        print(f"  {row['rank']:2d}. {row['question']}")
        print(f"      (유사도: {row['similarity']:.4f})")
    print("=" * 60)


if __name__ == "__main__":
    main()
