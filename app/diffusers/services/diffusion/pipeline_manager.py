# 모델을 서버 시작 후 1번만 로딩하고 재사용합니다.
# 6GB에서 필요한 옵션(슬라이싱/타일링) 기본 적용입니다.

import torch
from diffusers import AutoPipelineForText2Image
from core.config import MODEL_ID, DEVICE, DTYPE, HF_CACHE_DIR

_PIPELINE = None


def _torch_dtype():
    if DTYPE.lower() == "float16":
        return torch.float16
    if DTYPE.lower() == "bfloat16":
        return torch.bfloat16
    return torch.float32


def get_pipeline():
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE

    dtype = _torch_dtype()

    pipe = AutoPipelineForText2Image.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        cache_dir=str(HF_CACHE_DIR),
        variant="fp16" if dtype in (torch.float16, torch.bfloat16) else None,
        use_safetensors=True,
    )

    # RTX 3050 6GB 안정 옵션
    try:
        pipe.enable_attention_slicing()  # 메모리 절약(속도 약간 감소)
    except Exception:
        pass

    try:
        pipe.enable_vae_tiling()  # 고해상도/VRAM 부족 시 안정
    except Exception:
        pass

    # 가능하면 xformers (설치되어 있을 때만)
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass

    # 디바이스 이동: CUDA 사용 가능하면 CUDA로, 아니면 CPU로
    # 단, float16/bfloat16은 CPU에서 지원 안되므로 에러 발생 가능
    if DEVICE == "cuda" and torch.cuda.is_available():
        pipe = pipe.to("cuda")
    else:
        # CPU로 이동할 때는 float32만 지원
        if dtype in (torch.float16, torch.bfloat16):
            raise RuntimeError(
                f"Device '{DEVICE}' does not support {dtype}. "
                "Please use 'cuda' device or set DTYPE='float32' for CPU."
            )
        pipe = pipe.to("cpu")

    _PIPELINE = pipe
    return _PIPELINE
