"""
CV Service - FastAPI 애플리케이션
YOLO를 사용한 객체 검출 서비스
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from typing import List
import os
import shutil
from pathlib import Path
from datetime import datetime
import logging

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# FastAPI 앱 생성
app = FastAPI(
    title="CV Service",
    description="YOLO를 사용한 객체 검출 서비스",
    version="1.0.0"
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 경로 설정
BASE_DIR = Path(__file__).parent
YOLO_DIR = BASE_DIR / "app" / "yolo"
DATA_DIR = BASE_DIR / "app" / "data" / "yolo"
MODEL_PATH = YOLO_DIR / "yolo11n.pt"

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
        raise ValueError(f"지원하지 않는 작업 타입입니다: {task_type}. 지원 타입: {VALID_TASK_TYPES}")
    
    task_dir = DATA_DIR / task_type
    original_dir = task_dir / "original"
    result_dir = task_dir / "result"
    
    # 디렉토리 생성
    original_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    
    logger.debug(f"작업 타입 '{task_type}' 디렉토리 생성 완료: {original_dir}, {result_dir}")
    
    return original_dir, result_dir

# YOLO detection 모듈 import
try:
    from app.yolo.yolo_detection import detect_objects
    logger.info("YOLO detection 모듈 로드 완료")
except ImportError as e:
    logger.error(f"YOLO detection 모듈 import 실패: {e}")
    raise

# 이미지 파일 제공 엔드포인트
@app.get("/yolo/image/{file_path:path}")
async def get_image(file_path: str):
    """
    이미지 파일 제공 엔드포인트
    
    Args:
        file_path: app/data/yolo/... 또는 app/yolo/temp/... 형식의 상대 경로 (URL 인코딩 가능)
    """
    try:
        logger.info(f"이미지 요청 받음: {file_path}")
        logger.info(f"BASE_DIR: {BASE_DIR}")
        logger.info(f"BASE_DIR 절대 경로: {BASE_DIR.resolve()}")
        
        # URL 디코딩 (경로가 인코딩되어 있을 수 있음)
        try:
            decoded_path = file_path
            # URL 인코딩된 부분이 있으면 디코딩
            if '%' in file_path:
                from urllib.parse import unquote
                decoded_path = unquote(file_path)
                logger.info(f"URL 디코딩: {file_path} -> {decoded_path}")
        except Exception as e:
            logger.warning(f"URL 디코딩 실패, 원본 경로 사용: {e}")
            decoded_path = file_path
        
        # 경로 보안 검증 (상위 디렉토리 접근 방지)
        if '..' in decoded_path:
            logger.warning(f"잘못된 경로 접근 시도: {decoded_path}")
            raise HTTPException(status_code=400, detail="Invalid path")
        
        # 파일 경로 구성 (슬래시로 정규화된 경로를 Windows 경로로 변환)
        # file_path는 이미 app/data/yolo/... 형식의 슬래시 경로
        # 백슬래시를 슬래시로 정규화 (여러 번 변환하여 확실히 처리)
        normalized_path = decoded_path.replace('\\\\', '/').replace('\\', '/')  # 백슬래시를 슬래시로 정규화
        # 중복 슬래시 제거 (여러 번 반복하여 확실히 처리, http:// 같은 경우는 유지)
        while '//' in normalized_path and not normalized_path.startswith('http://') and not normalized_path.startswith('https://'):
            normalized_path = normalized_path.replace('//', '/')
        
        # Path 객체는 자동으로 OS에 맞는 경로 구분자를 사용
        # 슬래시를 Path 객체에 전달하면 자동으로 변환됨
        full_path = BASE_DIR / normalized_path
        
        logger.info(f"정규화된 경로: {normalized_path}")
        logger.info(f"구성된 전체 경로: {full_path}")
        logger.info(f"절대 경로: {full_path.resolve()}")
        
        logger.info(f"요청 경로: {file_path}")
        logger.info(f"정규화된 경로: {normalized_path}")
        logger.info(f"BASE_DIR: {BASE_DIR}")
        logger.info(f"파일 경로 구성: {full_path}")
        logger.info(f"절대 경로: {full_path.resolve()}")
        logger.info(f"파일 존재 여부: {full_path.exists()}")
        if full_path.exists():
            logger.info(f"파일인지: {full_path.is_file()}")
            logger.info(f"파일 크기: {full_path.stat().st_size} bytes")
        else:
            # 디렉토리 존재 여부 확인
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
        image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.webp']
        if full_path.suffix.lower() not in image_extensions:
            logger.warning(f"이미지 파일이 아님: {full_path.suffix}")
            raise HTTPException(status_code=400, detail="Not an image file")
        
        logger.info(f"이미지 파일 제공: {full_path}")
        
        # Content-Type 헤더 설정
        content_type = "image/jpeg"
        if full_path.suffix.lower() in ['.png']:
            content_type = "image/png"
        elif full_path.suffix.lower() in ['.gif']:
            content_type = "image/gif"
        elif full_path.suffix.lower() in ['.webp']:
            content_type = "image/webp"
        
        return FileResponse(
            str(full_path),
            media_type=content_type,
            headers={
                "Cache-Control": "public, max-age=3600",
                "Access-Control-Allow-Origin": "*"
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"이미지 제공 중 오류 발생: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"서버 오류: {str(e)}")


@app.get("/")
async def root():
    """서비스 상태 확인"""
    # 테스트: 실제 파일 목록 확인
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
            "redoc": "/redoc"
        },
        "test_files_found": len(test_files),
        "sample_files": test_files
    }


@app.post("/yolo/upload")
async def upload_and_detect(
    files: List[UploadFile] = File(...),
    task_type: str = Query("detection", description="작업 타입: detection, classification, segment, pose")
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
    logger.info(f"파일 업로드 요청 받음: {len(files)}개 파일, 작업 타입: {task_type}")
    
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
            detail=f"지원하지 않는 작업 타입입니다: {task_type}. 지원 타입: {VALID_TASK_TYPES}"
        )
    
    # 현재는 detection만 구현되어 있음
    if task_type != "detection":
        raise HTTPException(
            status_code=501,
            detail=f"{task_type} 작업은 아직 구현되지 않았습니다. 현재는 detection만 지원합니다."
        )
    
    # 임시 저장 디렉토리 (EC2에서만 사용, S3에는 저장하지 않음)
    TEMP_DIR = BASE_DIR / "app" / "yolo" / "temp"
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"작업 타입: {task_type}, 임시 디렉토리: {TEMP_DIR}")
    
    results = []
    
    try:
        for file in files:
            # 파일 타입 검증 (이미지만 허용)
            if not file.content_type or not file.content_type.startswith('image/'):
                results.append({
                    "filename": file.filename,
                    "success": False,
                    "error": "이미지 파일만 업로드 가능합니다."
                })
                continue
            
            # 타임스탬프 생성
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            
            # 임시 원본 파일 저장 경로 (EC2 임시 디렉토리)
            original_filename = f"{timestamp}_{file.filename}"
            temp_original_path = TEMP_DIR / original_filename
            
            # 임시 원본 파일 저장 (EC2에서만)
            with open(temp_original_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            logger.info(f"임시 원본 파일 저장 완료: {temp_original_path}")
            
            # 임시 결과 파일 경로 (EC2 임시 디렉토리)
            result_filename = f"result_{timestamp}_{file.filename}"
            temp_result_path = TEMP_DIR / result_filename
            
            # YOLO detection 수행 (임시 경로에 저장)
            detection_result = detect_objects(
                image_path=str(temp_original_path),
                model_path=str(MODEL_PATH),
                confidence_threshold=0.25,
                save_detection_path=str(temp_result_path)
            )
            
            if detection_result["success"]:
                logger.info(
                    f"Detection 완료: {file.filename} - "
                    f"사람 {detection_result['person_count']}명, "
                    f"총 {detection_result['total_detections']}개 객체 검출"
                )
                
                # 임시 파일이 실제로 저장되었는지 확인
                if not temp_result_path.exists():
                    logger.error(f"임시 결과 파일이 존재하지 않음: {temp_result_path}")
                    results.append({
                        "filename": file.filename,
                        "task_type": task_type,
                        "success": False,
                        "error": f"결과 파일이 저장되지 않았습니다: {temp_result_path}"
                    })
                    continue
                
                logger.info(f"임시 결과 파일 확인됨: {temp_result_path}, 크기: {temp_result_path.stat().st_size} bytes")
                
                # 임시 경로를 상대 경로로 변환 (임시 디렉토리 기준)
                temp_original_relative = temp_original_path.relative_to(BASE_DIR)
                temp_result_relative = temp_result_path.relative_to(BASE_DIR)
                
                # 백슬래시를 슬래시로 변환
                temp_original_str = str(temp_original_relative).replace('\\', '/').replace('//', '/')
                temp_result_str = str(temp_result_relative).replace('\\', '/').replace('//', '/')
                
                logger.info(f"임시 경로 반환 - 원본: {temp_original_str}, 결과: {temp_result_str}")
                
                results.append({
                    "filename": file.filename,
                    "task_type": task_type,
                    "success": True,
                    "original_path": temp_original_str,  # 임시 경로
                    "result_path": temp_result_str,  # 임시 경로
                    "person_count": detection_result["person_count"],
                    "total_detections": detection_result["total_detections"],
                    "detections": detection_result["detections"][:10],  # 최대 10개만 반환
                    "message": f"성공적으로 처리되었습니다. 사람 {detection_result['person_count']}명 검출"
                })
            else:
                logger.error(f"Detection 실패: {file.filename} - {detection_result.get('error')}")
                temp_original_relative = temp_original_path.relative_to(BASE_DIR)
                temp_original_str = str(temp_original_relative).replace('\\', '/')
                
                results.append({
                    "filename": file.filename,
                    "task_type": task_type,
                    "success": False,
                    "original_path": temp_original_str,
                    "error": detection_result.get("error", "Unknown error")
                })
        
        return JSONResponse(content={
            "success": True,
            "processed_count": len([r for r in results if r.get("success")]),
            "total_count": len(results),
            "results": results
        })
    
    except Exception as e:
        logger.error(f"업로드 처리 중 오류 발생: {e}")
        raise HTTPException(status_code=500, detail=f"서버 오류: {str(e)}")


@app.post("/yolo/save")
async def save_to_s3(
    original_path: str = Query(..., description="원본 파일 경로 (임시 경로)"),
    result_path: str = Query(..., description="결과 파일 경로 (임시 경로)"),
    task_type: str = Query("detection", description="작업 타입: detection, classification, segment, pose")
):
    """
    임시 파일을 S3에 저장하는 엔드포인트
    다운로드 버튼 클릭 시 호출됨
    """
    try:
        # 작업 타입 검증
        if task_type not in VALID_TASK_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"지원하지 않는 작업 타입입니다: {task_type}. 지원 타입: {VALID_TASK_TYPES}"
            )
        
        # S3 디렉토리 가져오기
        original_dir, result_dir = get_task_directories(task_type)
        
        # 임시 파일 경로 구성
        temp_original_path = BASE_DIR / original_path
        temp_result_path = BASE_DIR / result_path
        
        # 임시 파일 존재 확인
        if not temp_original_path.exists():
            raise HTTPException(status_code=404, detail=f"임시 원본 파일을 찾을 수 없습니다: {original_path}")
        if not temp_result_path.exists():
            raise HTTPException(status_code=404, detail=f"임시 결과 파일을 찾을 수 없습니다: {result_path}")
        
        # 타임스탬프 생성 (파일명에 포함)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        
        # S3에 저장할 파일명 생성
        original_filename = temp_original_path.name
        result_filename = temp_result_path.name
        
        # S3 저장 경로
        s3_original_path = original_dir / original_filename
        s3_result_path = result_dir / result_filename
        
        # S3에 파일 복사
        shutil.copy2(temp_original_path, s3_original_path)
        shutil.copy2(temp_result_path, s3_result_path)
        
        logger.info(f"S3 저장 완료 - 원본: {s3_original_path}, 결과: {s3_result_path}")
        
        # S3 경로를 상대 경로로 변환
        s3_original_relative = s3_original_path.relative_to(BASE_DIR)
        s3_result_relative = s3_result_path.relative_to(BASE_DIR)
        
        s3_original_str = str(s3_original_relative).replace('\\', '/')
        s3_result_str = str(s3_result_relative).replace('\\', '/')
        
        return JSONResponse(content={
            "success": True,
            "message": "S3에 저장되었습니다.",
            "original_path": s3_original_str,
            "result_path": s3_result_str
        })
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"S3 저장 중 오류 발생: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"서버 오류: {str(e)}")


@app.get("/yolo/files")
async def list_files(
    task_type: str = Query("detection", description="작업 타입: detection, classification, segment, pose")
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
                detail=f"지원하지 않는 작업 타입입니다: {task_type}. 지원 타입: {VALID_TASK_TYPES}"
            )
        
        # 작업 타입에 따른 디렉토리 가져오기
        original_dir, result_dir = get_task_directories(task_type)
        
        original_files = []
        result_files = []
        
        # 원본 파일 목록
        for file_path in original_dir.glob("*"):
            if file_path.is_file():
                # 경로를 슬래시로 정규화 (Windows 백슬래시 문제 해결)
                path_str = str(file_path.relative_to(BASE_DIR)).replace('\\', '/')
                original_files.append({
                    "filename": file_path.name,
                    "path": path_str,
                    "size": file_path.stat().st_size,
                    "modified": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat()
                })
        
        # 작업 결과 파일 목록
        for file_path in result_dir.glob("*"):
            if file_path.is_file():
                # 경로를 슬래시로 정규화 (Windows 백슬래시 문제 해결)
                path_str = str(file_path.relative_to(BASE_DIR)).replace('\\', '/')
                result_files.append({
                    "filename": file_path.name,
                    "path": path_str,
                    "size": file_path.stat().st_size,
                    "modified": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat()
                })
        
        return JSONResponse(content={
            "success": True,
            "task_type": task_type,
            "original_files": original_files,
            "result_files": result_files
        })
    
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
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        reload=True,  # 개발 중 자동 리로드 활성화
        reload_dirs=[str(BASE_DIR)],  # 이 디렉토리 내 파일 변경 시 리로드
        reload_includes=["*.py"],  # .py 파일 변경 시 리로드
        log_level="info"
    )

