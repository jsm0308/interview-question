"""설정 파일 로드 및 프로젝트 전역 상수 관리 모듈."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """프로젝트 루트 디렉토리를 반환한다.

    Returns:
        프로젝트 최상위 경로 (config.yaml이 위치한 디렉토리).
    """
    return Path(__file__).resolve().parent.parent


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """YAML 설정 파일을 읽어 딕셔너리로 반환한다.

    Args:
        config_path: 설정 파일 경로. ``None``이면 프로젝트 루트의 ``config.yaml``을 사용한다.

    Returns:
        설정 딕셔너리.

    Raises:
        FileNotFoundError: 설정 파일이 존재하지 않을 때.
        yaml.YAMLError: YAML 파싱에 실패했을 때.
    """
    if config_path is None:
        config_path = get_project_root() / "config.yaml"
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {config_path}")

    with open(config_path, encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)

    return config


def resolve_path(relative_path: str) -> Path:
    """프로젝트 루트 기준의 상대 경로를 절대 경로로 변환한다.

    Args:
        relative_path: config.yaml에 기록된 상대 경로 문자열.

    Returns:
        절대 경로 ``Path`` 객체.
    """
    return get_project_root() / relative_path


def setup_logging(config: dict[str, Any] | None = None) -> None:
    """로깅 설정을 초기화한다.

    Args:
        config: 전체 설정 딕셔너리. ``None``이면 기본값(INFO)을 사용한다.
    """
    log_cfg = (config or {}).get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)
    fmt = log_cfg.get("format", "%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    logging.basicConfig(
        level=level,
        format=fmt,
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
