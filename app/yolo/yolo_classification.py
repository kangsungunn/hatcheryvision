"""
YOLO Classification 모듈
이미지 전체를 분류하고 결과를 반환하는 함수

주의: 이 모듈은 EC2 역할(yolo 폴더)에서 실행되며,
결과물 저장 경로는 호출하는 쪽에서 지정해야 합니다.
일반적으로 S3 역할(data/yolo/classification/)에 저장되어야 합니다.
"""

try:
    from ultralytics import YOLO
    import cv2
    import os
    from typing import Dict, Optional, List
except ImportError as e:
    print(f"Error: 필요한 라이브러리가 설치되지 않았습니다. {e}")
    print("Please install it using: pip install ultralytics opencv-python")
    raise


def classify_image(
    image_path: str,
    model_path: str = "yolo11n.pt",
    confidence_threshold: float = 0.25,
    top_k: int = 5,
    save_classification_path: Optional[str] = None,
) -> Dict:
    """
    이미지 전체를 분류하는 함수

    Args:
        image_path: 원본 이미지 파일 경로
        model_path: YOLO 모델 파일 경로 (기본값: yolo11n.pt)
        confidence_threshold: 신뢰도 임계값 (기본값: 0.25)
        top_k: 상위 몇 개의 클래스를 반환할지 (기본값: 5)
        save_classification_path: 분류 결과 이미지를 저장할 경로 (None이면 저장하지 않음)

    Returns:
        Dict: 분류 결과 정보
        {
            "person_count": int,  # 사람이 포함된 경우 1, 아니면 0
            "total_classifications": int,  # 총 분류 결과 수
            "classifications": List[Dict],  # 분류된 클래스 정보 리스트 (상위 top_k개)
            "top_class": str,  # 가장 높은 확률의 클래스 이름
            "top_confidence": float,  # 가장 높은 확률
            "output_path": str,  # 저장된 결과 이미지 경로 (저장한 경우)
            "success": bool  # 성공 여부
        }
    """
    # 이미지 파일 존재 확인
    if not os.path.exists(image_path):
        return {
            "success": False,
            "error": f"이미지 파일을 찾을 수 없습니다: {image_path}",
            "person_count": 0,
            "total_classifications": 0,
            "classifications": [],
            "top_class": None,
            "top_confidence": 0.0,
            "output_path": None,
        }

    try:
        # 이미지 로드
        image = cv2.imread(image_path)
        if image is None:
            return {
                "success": False,
                "error": f"이미지를 읽을 수 없습니다: {image_path}",
                "person_count": 0,
                "total_classifications": 0,
                "classifications": [],
                "top_class": None,
                "top_confidence": 0.0,
                "output_path": None,
            }

        image_height, image_width = image.shape[:2]

        # YOLO 모델 로드 및 분류 수행
        model = YOLO(model_path)
        # task='classify'로 분류 모드로 실행
        # verbose=False로 출력 최소화
        results = model.predict(
            image_path,
            task="classify",
            conf=confidence_threshold,
            show=False,
            verbose=False,
        )

        # 원본 이미지 복사 (분류 결과를 표시할 이미지)
        annotated_frame = image.copy()

        # 분류 결과 정보 수집
        classifications = []
        top_class = None
        top_confidence = 0.0
        person_count = 0

        for result in results:
            # Classification 결과는 probs 속성에 있음
            probs = result.probs

            if probs is None:
                print("Warning: No classification probabilities found")
                continue

            # 상위 top_k개 클래스 가져오기
            top_k_indices = probs.top5  # 상위 5개 인덱스
            top_k_probs = probs.top5conf  # 상위 5개 확률

            # 실제로는 top_k 파라미터에 따라 동적으로 가져와야 하지만,
            # ultralytics는 top5를 기본 제공하므로 이를 활용
            num_classes = min(top_k, len(top_k_indices))

            for i in range(num_classes):
                class_id = int(top_k_indices[i])
                confidence = float(top_k_probs[i])
                class_name = model.names[class_id] if hasattr(model, 'names') else f"class_{class_id}"

                classification_info = {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "rank": i + 1,  # 순위 (1부터 시작)
                }

                classifications.append(classification_info)

                # 첫 번째(가장 높은 확률) 클래스 저장
                if i == 0:
                    top_class = class_name
                    top_confidence = confidence

                # 사람(person) 클래스인지 확인
                if class_id == 0 or "person" in class_name.lower():
                    person_count = 1

        # 결과 이미지에 분류 결과 텍스트 추가
        # 상위 3개 클래스만 이미지에 표시
        display_count = min(3, len(classifications))
        y_offset = 30
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2

        for i in range(display_count):
            cls_info = classifications[i]
            label = f"{i+1}. {cls_info['class_name']}: {cls_info['confidence']:.2%}"

            # 텍스트 배경 그리기
            (text_width, text_height), baseline = cv2.getTextSize(
                label, font, font_scale, thickness
            )
            cv2.rectangle(
                annotated_frame,
                (10, y_offset - text_height - 5),
                (10 + text_width, y_offset + 5),
                (0, 0, 0),  # 검은색 배경
                -1,
            )

            # 텍스트 그리기
            cv2.putText(
                annotated_frame,
                label,
                (10, y_offset),
                font,
                font_scale,
                (255, 255, 255),  # 흰색 텍스트
                thickness,
            )

            y_offset += 35

        # 결과 이미지 저장
        output_path = None
        if save_classification_path:
            # 디렉토리가 없으면 생성
            os.makedirs(os.path.dirname(save_classification_path), exist_ok=True)
            # 파일 저장 성공 여부 확인
            success = cv2.imwrite(save_classification_path, annotated_frame)
            if not success:
                raise Exception(f"이미지 저장 실패: {save_classification_path}")
            # 파일이 실제로 생성되었는지 확인
            if not os.path.exists(save_classification_path):
                raise Exception(f"파일이 생성되지 않음: {save_classification_path}")
            output_path = save_classification_path

        return {
            "success": True,
            "person_count": person_count,
            "total_classifications": len(classifications),
            "classifications": classifications,
            "top_class": top_class,
            "top_confidence": top_confidence,
            "output_path": output_path,
            "error": None,
        }

    except Exception as e:
        return {
            "success": False,
            "error": f"Classification 중 오류 발생: {str(e)}",
            "person_count": 0,
            "total_classifications": 0,
            "classifications": [],
            "top_class": None,
            "top_confidence": 0.0,
            "output_path": None,
        }

