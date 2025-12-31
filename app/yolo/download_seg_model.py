"""
YOLO Segmentation 모델 다운로드 스크립트
yolo11n-seg.pt 모델을 Ultralytics에서 다운로드하여 cv.krodaay.site/app/data/yolo/models/ 디렉토리에 저장합니다.
"""

import os
from pathlib import Path
from ultralytics import YOLO

def download_segmentation_model():
    """YOLO segmentation 모델을 다운로드합니다."""
    # 모델 저장 디렉토리 (app/data/yolo/models)
    script_dir = Path(__file__).parent
    base_dir = script_dir.parent.parent.parent
    models_dir = base_dir / "app" / "data" / "yolo" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    model_name = "yolo11n-seg.pt"
    model_path = models_dir / model_name
    
    print(f"다운로드 시작: {model_name}")
    print(f"저장 경로: {model_path}")
    
    try:
        # YOLO 모델 로드 (자동으로 다운로드됨)
        print("모델 다운로드 중...")
        model = YOLO(model_name)
        
        # 모델이 다운로드된 위치 확인
        # Ultralytics는 기본적으로 ~/.ultralytics/weights/ 에 저장
        # 하지만 우리는 로컬 디렉토리에 복사하고 싶음
        
        # 모델을 models 디렉토리로 복사
        # YOLO가 이미 로드했으므로, weights 디렉토리에서 찾아서 복사
        from ultralytics.utils import WEIGHTS_DIR
        default_model_path = Path(WEIGHTS_DIR) / model_name
        
        if default_model_path.exists():
            print(f"기본 위치에서 모델 발견: {default_model_path}")
            # models 디렉토리로 복사
            import shutil
            shutil.copy2(default_model_path, model_path)
            print(f"✅ 모델 다운로드 및 저장 완료: {model_path}")
        else:
            # 모델이 이미 로드되었으므로, 직접 저장 시도
            # YOLO 모델 객체에서 가중치를 저장
            import shutil
            # 모델 파일을 직접 저장
            if hasattr(model, 'ckpt_path') and model.ckpt_path:
                shutil.copy2(model.ckpt_path, model_path)
            else:
                # 대체 방법: 모델을 다시 로드하여 저장
                model = YOLO(model_name)
                # weights 디렉토리에서 다시 확인
                default_model_path = Path(WEIGHTS_DIR) / model_name
                if default_model_path.exists():
                    shutil.copy2(default_model_path, model_path)
                else:
                    raise Exception(f"모델을 찾을 수 없습니다: {model_name}")
            print(f"✅ 모델 저장 완료: {model_path}")
        
        # 파일 크기 확인
        if model_path.exists():
            file_size = model_path.stat().st_size / (1024 * 1024)  # MB
            print(f"모델 파일 크기: {file_size:.2f} MB")
            return True
        else:
            print("❌ 모델 파일이 저장되지 않았습니다.")
            return False
            
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("YOLO Segmentation 모델 다운로드")
    print("=" * 50)
    
    success = download_segmentation_model()
    
    if success:
        print("\n✅ 다운로드 완료!")
        print("이제 segment 작업을 사용할 수 있습니다.")
    else:
        print("\n❌ 다운로드 실패")
        print("수동으로 다운로드하거나 다시 시도해주세요.")

