"""
CV Service - FastAPI 애플리케이션
YOLO를 사용한 객체 검출 서비스

주의: 이 파일은 app/yolo 디렉토리에서 실행되며,
실제 detection 작업은 yolo_detection.py에서 수행됩니다.
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from typing import List
import os
import shutil
from pathlib import Path
from datetime import datetime
import logging

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# FastAPI 앱 생성
app = FastAPI(
    title="CV Service", description="YOLO를 사용한 객체 검출 서비스", version="1.0.0"
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 경로 설정 (app/yolo/main.py 기준)
# __file__ = app/yolo/main.py
# parent = app/yolo
# parent.parent = app
# parent.parent.parent = cv.krodaay.site (BASE_DIR)
BASE_DIR = Path(__file__).resolve().parent.parent.parent
YOLO_DIR = Path(__file__).resolve().parent  # app/yolo
DATA_DIR = BASE_DIR / "app" / "data" / "yolo"
MODELS_DIR = DATA_DIR / "models"  # 모델 파일 저장 디렉토리
MODEL_PATH = MODELS_DIR / "yolo11n.pt"

# 지원하는 작업 타입
VALID_TASK_TYPES = ["detection", "classification", "segment", "pose"]


def get_task_directories(task_type: str) -> tuple[Path, Path]:
    """
    작업 타입에 따른 원본 및 결과 디렉토리 경로 반환

    Args:
        task_type: 작업 타입 (detection, classification, segment, pose)

    Returns:
        tuple: (original_dir, result_dir)
    """
    if task_type not in VALID_TASK_TYPES:
        raise ValueError(
            f"지원하지 않는 작업 타입입니다: {task_type}. 지원 타입: {VALID_TASK_TYPES}"
        )

    task_dir = DATA_DIR / task_type
    original_dir = task_dir / "original"
    result_dir = task_dir / "result"

    # 디렉토리 생성
    original_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    logger.debug(
        f"작업 타입 '{task_type}' 디렉토리 생성 완료: {original_dir}, {result_dir}"
    )

    return original_dir, result_dir


# YOLO detection 모듈 import
try:
    from yolo_detection import detect_objects

    logger.info("YOLO detection 모듈 로드 완료")
except ImportError as e:
    logger.error(f"YOLO detection 모듈 import 실패: {e}")
    raise

# YOLO segment 모듈 import
try:
    from yolo_segment import segment_objects

    logger.info("YOLO segment 모듈 로드 완료")
except ImportError as e:
    logger.error(f"YOLO segment 모듈 import 실패: {e}")
    raise

# YOLO pose 모듈 import
try:
    from yolo_pose import estimate_pose

    logger.info("YOLO pose 모듈 로드 완료")
except ImportError as e:
    logger.error(f"YOLO pose 모듈 import 실패: {e}")
    raise

# YOLO classification 모듈 import
try:
    from yolo_classification import classify_image

    logger.info("YOLO classification 모듈 로드 완료")
except ImportError as e:
    logger.error(f"YOLO classification 모듈 import 실패: {e}")
    raise


# 이미지 파일 제공 엔드포인트
@app.get("/yolo/image/{file_path:path}")
async def get_image(file_path: str):
    """
    이미지 파일 제공 엔드포인트

    Args:
        file_path: app/data/yolo/... 형식의 상대 경로 (URL 인코딩 가능)
    """
    try:
        logger.info(f"이미지 요청 받음: {file_path}")
        logger.info(f"BASE_DIR: {BASE_DIR}")
        logger.info(f"BASE_DIR 절대 경로: {BASE_DIR.resolve()}")

        # URL 디코딩 (경로가 인코딩되어 있을 수 있음)
        try:
            decoded_path = file_path
            # URL 인코딩된 부분이 있으면 디코딩
            if "%" in file_path:
                from urllib.parse import unquote

                decoded_path = unquote(file_path)
                logger.info(f"URL 디코딩: {file_path} -> {decoded_path}")
        except Exception as e:
            logger.warning(f"URL 디코딩 실패, 원본 경로 사용: {e}")
            decoded_path = file_path

        # 경로 보안 검증 (상위 디렉토리 접근 방지)
        if ".." in decoded_path:
            logger.warning(f"잘못된 경로 접근 시도: {decoded_path}")
            raise HTTPException(status_code=400, detail="Invalid path")

        # 파일 경로 구성 (슬래시로 정규화된 경로를 Windows 경로로 변환)
        normalized_path = decoded_path.replace("\\\\", "/").replace("\\", "/")
        # 중복 슬래시 제거
        while (
            "//" in normalized_path
            and not normalized_path.startswith("http://")
            and not normalized_path.startswith("https://")
        ):
            normalized_path = normalized_path.replace("//", "/")

        full_path = BASE_DIR / normalized_path

        logger.info(f"정규화된 경로: {normalized_path}")
        logger.info(f"구성된 전체 경로: {full_path}")
        logger.info(f"절대 경로: {full_path.resolve()}")
        logger.info(f"파일 존재 여부: {full_path.exists()}")

        if full_path.exists():
            logger.info(f"파일인지: {full_path.is_file()}")
            logger.info(f"파일 크기: {full_path.stat().st_size} bytes")
        else:
            parent_dir = full_path.parent
            logger.info(f"부모 디렉토리 존재 여부: {parent_dir.exists()}")
            if parent_dir.exists():
                logger.info(f"부모 디렉토리 내용: {list(parent_dir.iterdir())[:5]}")

        # 파일 존재 확인
        if not full_path.exists() or not full_path.is_file():
            logger.error(f"파일을 찾을 수 없음: {full_path}")
            logger.error(f"절대 경로: {full_path.resolve()}")
            raise HTTPException(status_code=404, detail=f"File not found: {file_path}")

        # 이미지 파일인지 확인
        image_extensions = [".jpg", ".jpeg", ".png", ".gif", ".webp"]
        if full_path.suffix.lower() not in image_extensions:
            logger.warning(f"이미지 파일이 아님: {full_path.suffix}")
            raise HTTPException(status_code=400, detail="Not an image file")

        logger.info(f"이미지 파일 제공: {full_path}")

        # Content-Type 헤더 설정
        content_type = "image/jpeg"
        if full_path.suffix.lower() in [".png"]:
            content_type = "image/png"
        elif full_path.suffix.lower() in [".gif"]:
            content_type = "image/gif"
        elif full_path.suffix.lower() in [".webp"]:
            content_type = "image/webp"

        return FileResponse(
            str(full_path),
            media_type=content_type,
            headers={
                "Cache-Control": "public, max-age=3600",
                "Access-Control-Allow-Origin": "*",
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"이미지 제공 중 오류 발생: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"서버 오류: {str(e)}")


@app.get("/")
async def root():
    """서비스 상태 확인"""
    test_result_dir = DATA_DIR / "detection" / "result"
    test_files = []
    if test_result_dir.exists():
        test_files = [f.name for f in test_result_dir.glob("*.jpg")][:3]

    return {
        "service": "CV Service",
        "status": "running",
        "version": "1.0.0",
        "endpoints": {
            "upload": "/yolo/upload",
            "files": "/yolo/files",
            "image": "/yolo/image/{path}",
            "docs": "/docs",
            "redoc": "/redoc",
        },
        "test_files_found": len(test_files),
        "sample_files": test_files,
    }


@app.post("/yolo/upload")
async def upload_and_detect(
    files: List[UploadFile] = File(...),
    task_type: str = Query(
        "detection", description="작업 타입: detection, classification, segment, pose"
    ),
):
    """
    파일을 업로드하고 YOLO 작업을 수행하는 엔드포인트

    멀티파트 폼 데이터로 파일을 받아 처리합니다.
    - Content-Type: multipart/form-data (자동 설정)
    - 파일 필드명: 'files' (복수 파일 지원)

    Args:
        files: 업로드할 파일 리스트 (이미지 파일)
        task_type: 작업 타입 (detection, classification, segment, pose) - 기본값: detection

    Returns:
        JSONResponse: 업로드 및 작업 결과
    """
    logger.info(
        f"파일 업로드 요청 받음: {len(files)}개 파일, 작업 타입: '{task_type}' (repr: {repr(task_type)})"
    )

    if not files:
        raise HTTPException(status_code=400, detail="파일이 업로드되지 않았습니다.")

    # 멀티파트 파일 정보 로깅
    for idx, file in enumerate(files):
        logger.info(
            f"파일 #{idx + 1}: filename={file.filename}, "
            f"content_type={file.content_type}, "
            f"size={file.size if hasattr(file, 'size') else 'unknown'}"
        )

    # 작업 타입 검증
    if task_type not in VALID_TASK_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"지원하지 않는 작업 타입입니다: {task_type}. 지원 타입: {VALID_TASK_TYPES}",
        )

    # 구현된 작업 타입 확인
    implemented_tasks = ["detection", "segment", "pose", "classification"]
    if task_type not in implemented_tasks:
        raise HTTPException(
            status_code=501,
            detail=f"{task_type} 작업은 아직 구현되지 않았습니다. 현재 지원: {implemented_tasks}",
        )

    # 작업 타입에 따른 원본 및 결과 디렉토리 가져오기
    original_dir, result_dir = get_task_directories(task_type)

    logger.info(
        f"작업 타입: {task_type}, 원본 디렉토리: {original_dir}, 결과 디렉토리: {result_dir}"
    )

    results = []

    try:
        for file in files:
            # 파일 타입 검증 (이미지만 허용)
            if not file.content_type or not file.content_type.startswith("image/"):
                results.append(
                    {
                        "filename": file.filename,
                        "success": False,
                        "error": "이미지 파일만 업로드 가능합니다.",
                    }
                )
                continue

            # 타임스탬프 생성
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

            # 원본 파일 저장 경로 (data/yolo/{task_type}/original/)
            original_filename = f"{timestamp}_{file.filename}"
            original_path = original_dir / original_filename

            # 원본 파일 저장
            with open(original_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            logger.info(f"원본 파일 저장 완료: {original_path}")

            # 결과 파일 경로 (data/yolo/{task_type}/result/)
            result_filename = f"result_{timestamp}_{file.filename}"
            result_path = result_dir / result_filename

            # 작업 타입에 따라 적절한 함수 호출
            logger.info(
                f"🔍 [DEBUG] 처리 중인 파일: {file.filename}, task_type: '{task_type}' (type: {type(task_type)}, repr: {repr(task_type)})"
            )
            logger.info(
                f"🔍 [DEBUG] task_type 비교 테스트 - detection: {task_type == 'detection'}, segment: {task_type == 'segment'}, pose: {task_type == 'pose'}, classification: {task_type == 'classification'}"
            )
            if task_type == "detection":
                # YOLO detection 수행 (임시 경로에 저장)
                # detect_faces_only=True: 얼굴만 검출
                task_result = detect_objects(
                    image_path=str(original_path),
                    model_path=str(MODEL_PATH),
                    confidence_threshold=0.25,
                    save_detection_path=str(result_path),
                    detect_faces_only=True,  # 얼굴만 검출
                )
                result_key = "total_detections"
                items_key = "detections"
                task_name = "Detection"
            elif task_type == "segment":
                # YOLO segment 수행
                # segmentation을 위해서는 segmentation 전용 모델 사용
                seg_model_path = MODELS_DIR / "yolo11n-seg.pt"
                # segmentation 모델이 없으면 자동으로 다운로드됨
                model_path_to_use = (
                    str(seg_model_path) if seg_model_path.exists() else "yolo11n-seg.pt"
                )

                task_result = segment_objects(
                    image_path=str(original_path),
                    model_path=model_path_to_use,
                    confidence_threshold=0.25,
                    save_segment_path=str(result_path),
                )
                result_key = "total_segments"
                items_key = "segments"
                task_name = "Segmentation"
            elif task_type == "pose":
                # YOLO pose 수행
                # pose estimation을 위해서는 pose 전용 모델이 필요할 수 있음
                # 하지만 일반 모델(yolo11n.pt)로도 시도 가능
                # pose 전용 모델이 있으면 사용, 없으면 일반 모델 사용
                pose_model_path = MODELS_DIR / "yolo11n-pose.pt"
                if pose_model_path.exists():
                    model_path_to_use = str(pose_model_path)
                    logger.info(f"Using pose model: {model_path_to_use}")
                else:
                    # 일반 모델 사용 (pose estimation도 지원)
                    model_path_to_use = str(MODEL_PATH)
                    logger.info(f"Using general model for pose: {model_path_to_use}")

                task_result = estimate_pose(
                    image_path=str(original_path),
                    model_path=model_path_to_use,
                    confidence_threshold=0.25,
                    save_pose_path=str(result_path),
                )
                result_key = "total_poses"
                items_key = "poses"
                task_name = "Pose Estimation"
            elif task_type == "classification":
                # YOLO classification 수행
                # classification을 위해서는 classification 전용 모델 사용
                cls_model_path = MODELS_DIR / "yolo11n-cls.pt"
                if cls_model_path.exists():
                    model_path_to_use = str(cls_model_path)
                    logger.info(f"Using classification model: {model_path_to_use}")
                else:
                    # classification 모델이 없으면 일반 모델 사용 (동작하지 않을 수 있음)
                    model_path_to_use = str(MODEL_PATH)
                    logger.warning(
                        f"Classification model not found, using general model: {model_path_to_use}"
                    )

                task_result = classify_image(
                    image_path=str(original_path),
                    model_path=model_path_to_use,
                    confidence_threshold=0.25,
                    top_k=5,
                    save_classification_path=str(result_path),
                )
                result_key = "total_classifications"
                items_key = "classifications"
                task_name = "Classification"
            else:
                results.append(
                    {
                        "filename": file.filename,
                        "task_type": task_type,
                        "success": False,
                        "error": f"지원하지 않는 작업 타입: {task_type}",
                    }
                )
                continue

            if task_result["success"]:
                logger.info(
                    f"{task_name} 완료: {file.filename} - "
                    f"사람 {task_result['person_count']}명, "
                    f"총 {task_result.get(result_key, 0)}개 객체 처리"
                )

                # 결과 파일이 실제로 저장되었는지 확인
                if not result_path.exists():
                    logger.error(f"결과 파일이 존재하지 않음: {result_path}")
                    results.append(
                        {
                            "filename": file.filename,
                            "task_type": task_type,
                            "success": False,
                            "error": f"결과 파일이 저장되지 않았습니다: {result_path}",
                        }
                    )
                    continue

                logger.info(
                    f"결과 파일 확인됨: {result_path}, 크기: {result_path.stat().st_size} bytes"
                )

                # 경로를 상대 경로로 변환 (BASE_DIR 기준)
                original_relative = original_path.relative_to(BASE_DIR)
                result_relative = result_path.relative_to(BASE_DIR)

                # 백슬래시를 슬래시로 변환
                original_str = (
                    str(original_relative).replace("\\", "/").replace("//", "/")
                )
                result_str = str(result_relative).replace("\\", "/").replace("//", "/")

                logger.info(f"경로 반환 - 원본: {original_str}, 결과: {result_str}")

                # 결과 데이터 구성
                # classification의 경우 top_class와 top_confidence 추가
                result_data = {
                    "filename": file.filename,
                    "task_type": task_type,
                    "success": True,
                    "original_path": original_str,  # 원본 경로
                    "result_path": result_str,  # 결과 경로
                    "person_count": task_result["person_count"],
                    result_key: task_result.get(result_key, 0),
                    items_key: task_result.get(items_key, [])[:10],  # 최대 10개만 반환
                    "message": f"성공적으로 처리되었습니다. 사람 {task_result['person_count']}명 처리",
                }

                # classification의 경우 추가 정보 포함
                if task_type == "classification":
                    result_data["top_class"] = task_result.get("top_class")
                    result_data["top_confidence"] = task_result.get(
                        "top_confidence", 0.0
                    )

                results.append(result_data)
            else:
                logger.error(
                    f"{task_name} 실패: {file.filename} - {task_result.get('error')}"
                )
                original_relative = original_path.relative_to(BASE_DIR)
                original_str = str(original_relative).replace("\\", "/")

                results.append(
                    {
                        "filename": file.filename,
                        "task_type": task_type,
                        "success": False,
                        "original_path": original_str,
                        "error": task_result.get("error", "Unknown error"),
                    }
                )

        return JSONResponse(
            content={
                "success": True,
                "processed_count": len([r for r in results if r.get("success")]),
                "total_count": len(results),
                "results": results,
            }
        )

    except Exception as e:
        logger.error(f"업로드 처리 중 오류 발생: {e}")
        raise HTTPException(status_code=500, detail=f"서버 오류: {str(e)}")


@app.post("/yolo/save")
async def save_to_s3(
    original_path: str = Query(..., description="원본 파일 경로"),
    result_path: str = Query(..., description="결과 파일 경로"),
    task_type: str = Query(
        "detection", description="작업 타입: detection, classification, segment, pose"
    ),
):
    """
    파일이 이미 data/yolo/{task_type}/에 저장되어 있으므로,
    이 엔드포인트는 호환성을 위해 유지하지만 실제로는 아무 작업도 하지 않습니다.
    (파일은 이미 올바른 위치에 저장되어 있음)
    """
    try:
        # 작업 타입 검증
        if task_type not in VALID_TASK_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"지원하지 않는 작업 타입입니다: {task_type}. 지원 타입: {VALID_TASK_TYPES}",
            )

        # 파일 경로 구성
        original_file_path = BASE_DIR / original_path
        result_file_path = BASE_DIR / result_path

        # 파일 존재 확인
        if not original_file_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"원본 파일을 찾을 수 없습니다: {original_path}",
            )
        if not result_file_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"결과 파일을 찾을 수 없습니다: {result_path}",
            )

        logger.info(
            f"파일 확인 완료 - 원본: {original_file_path}, 결과: {result_file_path}"
        )
        logger.info("파일은 이미 올바른 위치에 저장되어 있습니다.")

        return JSONResponse(
            content={
                "success": True,
                "message": "파일이 이미 저장되어 있습니다.",
                "original_path": original_path,
                "result_path": result_path,
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"S3 저장 중 오류 발생: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"서버 오류: {str(e)}")


@app.get("/yolo/files")
async def list_files(
    task_type: str = Query(
        "detection", description="작업 타입: detection, classification, segment, pose"
    ),
):
    """
    업로드된 파일 목록 조회

    Args:
        task_type: 작업 타입 (detection, classification, segment, pose) - 기본값: detection
    """
    try:
        # 작업 타입 검증
        if task_type not in VALID_TASK_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"지원하지 않는 작업 타입입니다: {task_type}. 지원 타입: {VALID_TASK_TYPES}",
            )

        # 작업 타입에 따른 디렉토리 가져오기
        original_dir, result_dir = get_task_directories(task_type)

        original_files = []
        result_files = []

        # 원본 파일 목록
        for file_path in original_dir.glob("*"):
            if file_path.is_file():
                # 경로를 슬래시로 정규화 (Windows 백슬래시 문제 해결)
                path_str = str(file_path.relative_to(BASE_DIR)).replace("\\", "/")
                original_files.append(
                    {
                        "filename": file_path.name,
                        "path": path_str,
                        "size": file_path.stat().st_size,
                        "modified": datetime.fromtimestamp(
                            file_path.stat().st_mtime
                        ).isoformat(),
                    }
                )

        # 작업 결과 파일 목록
        for file_path in result_dir.glob("*"):
            if file_path.is_file():
                # 경로를 슬래시로 정규화 (Windows 백슬래시 문제 해결)
                path_str = str(file_path.relative_to(BASE_DIR)).replace("\\", "/")
                result_files.append(
                    {
                        "filename": file_path.name,
                        "path": path_str,
                        "size": file_path.stat().st_size,
                        "modified": datetime.fromtimestamp(
                            file_path.stat().st_mtime
                        ).isoformat(),
                    }
                )

        return JSONResponse(
            content={
                "success": True,
                "task_type": task_type,
                "original_files": original_files,
                "result_files": result_files,
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"파일 목록 조회 중 오류 발생: {e}")
        raise HTTPException(status_code=500, detail=f"서버 오류: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    # 포트 9007이 transformerservice에 할당되어 있으므로 9008 사용
    # 또는 환경 변수로 포트 지정 가능
    port = int(os.getenv("PORT", 9008))

    # 개발 모드: 자동 리로드 활성화
    # reload=True: 파일 변경 시 자동으로 서버 재시작
    # reload_dirs: 리로드를 감지할 디렉토리 지정 (BASE_DIR 전체)
    # log_level: 로그 레벨 설정
    # reload=True를 사용하려면 import string으로 앱을 전달해야 함
    # "main:app" = main.py 파일의 app 객체
    #
    # 참고: uvicorn은 헤더 크기 제한을 직접 설정할 수 없습니다.
    # 431 에러는 보통 프록시/게이트웨이에서 발생하므로,
    # 게이트웨이 설정(application.yaml)을 확인하세요.
    uvicorn.run(
        "main:app",  # import string 형식으로 전달 (reload 활성화를 위해 필수)
        host="0.0.0.0",
        port=port,
        reload=True,  # 개발 중 자동 리로드 활성화
        reload_dirs=[str(BASE_DIR)],  # 이 디렉토리 내 파일 변경 시 리로드
        reload_includes=["*.py"],  # .py 파일 변경 시 리로드
        log_level="info",
    )
