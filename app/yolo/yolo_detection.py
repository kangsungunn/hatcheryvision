"""
YOLO Detection 모듈
이미지에서 객체를 검출하고 결과를 반환하는 함수

주의: 이 모듈은 EC2 역할(yolo 폴더)에서 실행되며,
결과물 저장 경로는 호출하는 쪽에서 지정해야 합니다.
일반적으로 S3 역할(data/yolo/detection/)에 저장되어야 합니다.
"""

try:
    from ultralytics import YOLO
    import cv2
    import os
    import numpy as np
    from pathlib import Path
    from typing import Dict, List, Tuple, Optional
except ImportError as e:
    print(f"Error: 필요한 라이브러리가 설치되지 않았습니다. {e}")
    print("Please install it using: pip install ultralytics opencv-python")
    raise


def detect_faces_opencv(image: np.ndarray, cascade_path: Optional[str] = None) -> List[Tuple[int, int, int, int]]:
    """
    OpenCV Haar Cascade를 사용하여 얼굴 검출
    
    Args:
        image: OpenCV 이미지 (BGR 형식)
        cascade_path: Haar Cascade XML 파일 경로 (None이면 기본 경로 사용)
    
    Returns:
        List[Tuple[int, int, int, int]]: 검출된 얼굴 좌표 리스트 [(x, y, w, h), ...]
    """
    # Cascade 파일 경로 설정
    if cascade_path is None:
        # 현재 파일 기준으로 상대 경로 계산
        current_dir = Path(__file__).parent  # app/yolo
        base_dir = current_dir.parent.parent  # cv.krodaay.site
        cascade_path = str(base_dir / "app" / "data" / "opencv" / "haarcascade_frontalface_alt.xml")
    
    # Cascade 파일 존재 확인
    if not os.path.exists(cascade_path):
        print(f"Warning: Cascade 파일을 찾을 수 없습니다: {cascade_path}")
        return []
    
    # Cascade 분류기 로드
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    # 그레이스케일 변환 (얼굴 검출에 필요)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 얼굴 검출 (더 정확한 검출을 위한 파라미터 조정)
    # scaleFactor: 1.05로 낮춰서 더 정확하게 검출 (느리지만 정확)
    # minNeighbors: 4로 낮춰서 더 많은 얼굴 검출 (오검출 가능성 있지만 놓치는 얼굴 감소)
    # minSize: 이미지 크기에 따라 동적으로 조정
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,  # 더 작은 값 = 더 정확하지만 느림
        minNeighbors=4,    # 낮은 값 = 더 많은 얼굴 검출
        minSize=(20, 20),  # 최소 얼굴 크기 (더 작은 얼굴도 검출)
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    
    return faces.tolist() if len(faces) > 0 else []


def detect_objects(
    image_path: str,
    model_path: str = "yolo11n.pt",
    confidence_threshold: float = 0.25,
    save_detection_path: Optional[str] = None,
    detect_faces_only: bool = True  # 얼굴만 검출할지 여부
) -> Dict:
    """
    이미지에서 객체를 검출하는 함수 (얼굴만 검출 가능)

    Args:
        image_path: 원본 이미지 파일 경로
        model_path: YOLO 모델 파일 경로 (기본값: yolo11n.pt)
        confidence_threshold: 신뢰도 임계값 (기본값: 0.25)
        save_detection_path: 검출 결과 이미지를 저장할 경로 (None이면 저장하지 않음)
        detect_faces_only: True이면 얼굴만 검출, False이면 전체 객체 검출 (기본값: True)

    Returns:
        Dict: 검출 결과 정보
        {
            "person_count": int,  # 검출된 얼굴/사람 수
            "detections": List[Dict],  # 검출된 객체 정보 리스트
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
            "detections": [],
            "output_path": None
        }

    try:
        # 이미지 로드
        image = cv2.imread(image_path)
        if image is None:
            return {
                "success": False,
                "error": f"이미지를 읽을 수 없습니다: {image_path}",
                "person_count": 0,
                "detections": [],
                "output_path": None
            }
        
        image_height, image_width = image.shape[:2]
        
        if detect_faces_only:
            # 얼굴만 검출: OpenCV Haar Cascade를 사용하여 실제 얼굴 검출
            faces = detect_faces_opencv(image)
            
            # 원본 이미지 복사
            annotated_frame = image.copy()
            
            # 검출된 얼굴 정보 수집
            person_count = 0
            detections = []
            
            # YOLO person detection으로 confidence 추정 (얼굴 영역과 매칭)
            model = YOLO(model_path)
            yolo_results = model(image_path, conf=confidence_threshold, show=False)
            
            # YOLO person detection 결과 수집
            person_boxes = []
            for result in yolo_results:
                boxes = result.boxes
                for box in boxes:
                    class_id = int(box.cls[0])
                    if class_id == 0:  # person
                        confidence = float(box.conf[0])
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        person_boxes.append({
                            "bbox": (int(x1), int(y1), int(x2), int(y2)),
                            "confidence": confidence
                        })
            
            # 검출된 얼굴에 대해 처리
            for (face_x, face_y, face_w, face_h) in faces:
                # 얼굴 중심점 계산
                face_center_x = face_x + face_w // 2
                face_center_y = face_y + face_h // 2
                
                # 가장 가까운 person 바운딩 박스 찾기 (confidence 매칭)
                best_confidence = 0.8  # 기본값
                for person_box in person_boxes:
                    px1, py1, px2, py2 = person_box["bbox"]
                    person_center_x = (px1 + px2) // 2
                    person_center_y = (py1 + py2) // 2
                    
                    # 얼굴이 person 바운딩 박스 안에 있는지 확인
                    if px1 <= face_center_x <= px2 and py1 <= face_center_y <= py2:
                        best_confidence = person_box["confidence"]
                        break
                
                # 얼굴 영역 좌표 (YOLO 형식: x1, y1, x2, y2)
                face_x1 = face_x
                face_y1 = face_y
                face_x2 = face_x + face_w
                face_y2 = face_y + face_h
                
                detection_info = {
                    "class_id": 0,  # person
                    "class_name": "사람",
                    "confidence": best_confidence,  # 매칭된 person의 confidence 사용
                    "bbox": {
                        "x1": face_x1,
                        "y1": face_y1,
                        "x2": face_x2,
                        "y2": face_y2
                    }
                }
                detections.append(detection_info)
                
                # 얼굴 영역에 바운딩 박스 그리기
                cv2.rectangle(annotated_frame, (face_x1, face_y1), (face_x2, face_y2), (255, 0, 0), 2)
                
                # 라벨 추가 (영어로 표시하여 한글 깨짐 방지)
                label = f"person {best_confidence:.2f}"
                # 라벨 배경 그리기 (가독성 향상)
                (label_width, label_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                )
                cv2.rectangle(
                    annotated_frame,
                    (face_x1, face_y1 - label_height - 10),
                    (face_x1 + label_width, face_y1),
                    (255, 0, 0),
                    -1
                )
                cv2.putText(
                    annotated_frame,
                    label,
                    (face_x1, face_y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),  # 흰색 텍스트
                    2
                )
                
                person_count += 1
            
        else:
            # 기존 YOLO 방식 (전체 객체 검출)
            model = YOLO(model_path)
            results = model(image_path, conf=confidence_threshold, show=False)
            
            # 결과 이미지 생성 (바운딩 박스와 레이블이 그려진 이미지)
            annotated_frame = results[0].plot()
            
            # 검출된 객체 정보 수집
            person_count = 0
            detections = []
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    
                    # 클래스 이름 가져오기
                    class_name = model.names[class_id]
                    
                    detection_info = {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": confidence,
                        "bbox": {
                            "x1": int(x1),
                            "y1": int(y1),
                            "x2": int(x2),
                            "y2": int(y2)
                        }
                    }
                    
                    detections.append(detection_info)
                    
                    # 사람(person, class_id=0) 카운트
                    if class_id == 0:
                        person_count += 1

        # 결과 이미지 저장
        output_path = None
        if save_detection_path:
            # 디렉토리가 없으면 생성
            os.makedirs(os.path.dirname(save_detection_path), exist_ok=True)
            # 파일 저장 성공 여부 확인
            success = cv2.imwrite(save_detection_path, annotated_frame)
            if not success:
                raise Exception(f"이미지 저장 실패: {save_detection_path}")
            # 파일이 실제로 생성되었는지 확인
            if not os.path.exists(save_detection_path):
                raise Exception(f"파일이 생성되지 않음: {save_detection_path}")
            output_path = save_detection_path

        return {
            "success": True,
            "person_count": person_count,
            "total_detections": len(detections),
            "detections": detections,
            "output_path": output_path,
            "error": None
        }

    except Exception as e:
        return {
            "success": False,
            "error": f"Detection 중 오류 발생: {str(e)}",
            "person_count": 0,
            "detections": [],
            "output_path": None
        }


def detect_persons_only(
    image_path: str,
    model_path: str = "yolo11n.pt",
    confidence_threshold: float = 0.25,
    save_detection_path: Optional[str] = None
) -> Dict:
    """
    이미지에서 사람만 검출하는 함수 (detect_objects의 래퍼)

    Args:
        image_path: 원본 이미지 파일 경로
        model_path: YOLO 모델 파일 경로
        confidence_threshold: 신뢰도 임계값
        save_detection_path: 검출 결과 이미지를 저장할 경로

    Returns:
        Dict: 검출 결과 정보 (사람만 포함)
    """
    result = detect_objects(
        image_path=image_path,
        model_path=model_path,
        confidence_threshold=confidence_threshold,
        save_detection_path=save_detection_path
    )

    # 사람만 필터링
    if result["success"]:
        person_detections = [
            det for det in result["detections"]
            if det["class_id"] == 0  # person
        ]
        result["detections"] = person_detections
        result["total_detections"] = len(person_detections)

    return result

