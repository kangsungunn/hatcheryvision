import os
from pathlib import Path
import torch

# 프로젝트 루트: diffusers/
BASE_DIR = Path(__file__).resolve().parents[1]  # core/ -> diffusers/

OUTPUTS_DIR = BASE_DIR / "outputs"
IMAGES_DIR = OUTPUTS_DIR / "images"
META_DIR = OUTPUTS_DIR / "metadata"

# 모델 캐시 위치(원하면 바꾸세요)
HF_CACHE_DIR = Path(os.getenv("HF_HOME", str(BASE_DIR / ".hf_cache")))

# RTX 3050 6GB 기본 추천: SDXL Turbo
MODEL_ID = os.getenv("MODEL_ID", "stabilityai/sdxl-turbo")

# 디바이스/정밀도 - CUDA 사용 가능 여부 자동 감지
# CUDA가 사용 가능하면 cuda, 아니면 cpu
_DEVICE_ENV = os.getenv("DEVICE", "").lower()
if _DEVICE_ENV in ("cuda", "cpu"):
    DEVICE = _DEVICE_ENV
else:
    # CUDA 사용 가능 여부 자동 감지
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# DTYPE: CUDA가 있으면 float16, 없으면 float32 (float16은 CPU에서 지원 안됨)
_DTYPE_ENV = os.getenv("DTYPE", "").lower()
if _DTYPE_ENV in ("float16", "bfloat16", "float32"):
    DTYPE = _DTYPE_ENV
else:
    # CUDA가 있으면 float16, 없으면 float32
    DTYPE = "float16" if DEVICE == "cuda" else "float32"

# 6GB 안전 기본값 (Turbo 기준)
DEFAULT_WIDTH = int(os.getenv("DEFAULT_WIDTH", "768"))
DEFAULT_HEIGHT = int(os.getenv("DEFAULT_HEIGHT", "768"))
DEFAULT_STEPS = int(os.getenv("DEFAULT_STEPS", "4"))
DEFAULT_GUIDANCE = float(os.getenv("DEFAULT_GUIDANCE", "0.0"))

# OOM 방지 상한 (Turbo/6GB 기준 보수적으로)
MAX_WIDTH = int(os.getenv("MAX_WIDTH", "768"))
MAX_HEIGHT = int(os.getenv("MAX_HEIGHT", "768"))
MAX_STEPS = int(os.getenv("MAX_STEPS", "8"))

# 동시성 제한(6GB는 1이 운영적으로 안전)
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "1"))

# URL prefix (리버스프록시/도메인 붙이면 사용)
PUBLIC_IMAGE_BASE = os.getenv("PUBLIC_IMAGE_BASE", "/outputs/images")
PUBLIC_META_BASE = os.getenv("PUBLIC_META_BASE", "/outputs/metadata")
