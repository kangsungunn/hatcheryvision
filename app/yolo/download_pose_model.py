"""
YOLO Pose Estimation 모델 다운로드 스크립트
yolo11n-pose.pt 모델을 다운로드하여 cv.krodaay.site/app/data/yolo/models/ 디렉토리에 저장합니다.
"""

from ultralytics import YOLO
from pathlib import Path
import os
import logging

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def download_yolo_pose_model(model_name="yolo11n-pose.pt"):
    """
    YOLO pose estimation 모델을 다운로드합니다.

    Args:
        model_name: 다운로드할 모델 이름 (기본값: yolo11n-pose.pt)
    """
    # 모델 저장 디렉토리 (app/data/yolo/models)
    script_dir = Path(__file__).parent
    base_dir = script_dir.parent.parent.parent
    models_dir = base_dir / "app" / "data" / "yolo" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = models_dir / model_name

    logger.info(f"모델 저장 경로: {model_path}")
    logger.info(f"모델 저장 경로 (절대): {model_path.resolve()}")

    # 이미 모델이 존재하는지 확인
    if model_path.exists():
        file_size = model_path.stat().st_size
        logger.info(f"모델이 이미 존재합니다: {model_path}")
        logger.info(f"파일 크기: {file_size / (1024 * 1024):.2f} MB")
        return

    logger.info(f"모델 다운로드 시작: {model_name}")
    logger.info("이 작업은 몇 분 정도 걸릴 수 있습니다...")

    try:
        # YOLO 모델 로드 (모델이 없으면 자동으로 다운로드됨)
        model = YOLO(str(model_path))
        logger.info(f"모델 다운로드 완료: {model_path}")

        # 다운로드된 모델 확인
        if model_path.exists():
            file_size = model_path.stat().st_size
            logger.info(f"파일 크기: {file_size / (1024 * 1024):.2f} MB")
            logger.info("✅ 모델 다운로드 성공!")
        else:
            logger.error("❌ 모델 파일이 생성되지 않았습니다.")
    except Exception as e:
        logger.error(f"❌ 모델 다운로드 실패: {e}")
        raise


if __name__ == "__main__":
    download_yolo_pose_model()

