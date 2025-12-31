"""
YOLO Segmentation 모듈
이미지에서 객체를 세그멘테이션하고 결과를 반환하는 함수

주의: 이 모듈은 EC2 역할(yolo 폴더)에서 실행되며,
결과물 저장 경로는 호출하는 쪽에서 지정해야 합니다.
일반적으로 S3 역할(data/yolo/segment/)에 저장되어야 합니다.
"""

try:
    from ultralytics import YOLO
    import cv2
    import os
    import numpy as np
    from typing import Dict, Optional
except ImportError as e:
    print(f"Error: 필요한 라이브러리가 설치되지 않았습니다. {e}")
    print("Please install it using: pip install ultralytics opencv-python")
    raise


def segment_objects(
    image_path: str,
    model_path: str = "yolo11n.pt",
    confidence_threshold: float = 0.25,
    save_segment_path: Optional[str] = None,
) -> Dict:
    """
    이미지에서 객체를 세그멘테이션하는 함수

    Args:
        image_path: 원본 이미지 파일 경로
        model_path: YOLO 모델 파일 경로 (기본값: yolo11n.pt)
        confidence_threshold: 신뢰도 임계값 (기본값: 0.25)
        save_segment_path: 세그멘테이션 결과 이미지를 저장할 경로 (None이면 저장하지 않음)

    Returns:
        Dict: 세그멘테이션 결과 정보
        {
            "person_count": int,  # 검출된 사람 수
            "total_segments": int,  # 총 세그멘테이션 수
            "segments": List[Dict],  # 세그멘테이션된 객체 정보 리스트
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
            "total_segments": 0,
            "segments": [],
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
                "total_segments": 0,
                "segments": [],
                "output_path": None,
            }

        image_height, image_width = image.shape[:2]

        # YOLO 모델 로드
        # segmentation을 위해서는 segmentation 전용 모델이 필요함
        # yolo11n.pt는 detection 전용이므로, segmentation 모델을 사용해야 함
        model_file = os.path.basename(model_path)
        model_dir = os.path.dirname(model_path) if os.path.dirname(model_path) else "."

        # 모델 파일명에서 segmentation 모델로 변경
        # 예: yolo11n.pt -> yolo11n-seg.pt
        if "-seg" not in model_file:
            # segmentation 모델 파일명 생성
            base_name = model_file.replace(".pt", "")
            seg_model_name = f"{base_name}-seg.pt"
            seg_model_path = os.path.join(model_dir, seg_model_name)

            # segmentation 모델이 존재하는지 확인
            if os.path.exists(seg_model_path):
                print(f"Using segmentation model: {seg_model_path}")
                model = YOLO(seg_model_path)
            else:
                # segmentation 모델이 없으면 자동으로 다운로드
                print(f"Segmentation model not found. Downloading {seg_model_name}...")
                # YOLO가 자동으로 다운로드하도록 모델명만 전달
                model = YOLO(seg_model_name)
        else:
            # 이미 segmentation 모델인 경우
            model = YOLO(model_path)

        # task='segment'로 세그멘테이션 모드로 실행
        # verbose=False로 출력 최소화
        results = model.predict(
            image_path,
            task="segment",
            conf=confidence_threshold,
            show=False,
            verbose=False,
        )

        # 원본 이미지 복사 (세그멘테이션 마스크를 직접 그릴 이미지)
        # plot() 대신 수동으로 마스크를 그려야 정확한 segmentation 결과를 얻을 수 있음
        annotated_frame = image.copy()

        # 세그멘테이션된 객체 정보 수집
        person_count = 0
        segments = []

        # 각 객체마다 다른 색상 사용 (BGR 형식)
        colors = [
            (0, 255, 0),  # 초록색 (person)
            (255, 0, 0),  # 파란색
            (0, 0, 255),  # 빨간색
            (255, 255, 0),  # 청록색
            (255, 0, 255),  # 자홍색
            (0, 255, 255),  # 노란색
            (128, 0, 128),  # 보라색
            (255, 165, 0),  # 주황색
        ]

        for result in results:
            boxes = result.boxes
            masks = result.masks  # 세그멘테이션 마스크

            # boxes와 masks가 모두 있는지 확인
            if boxes is None or len(boxes) == 0:
                print("Warning: No boxes detected")
                continue

            # masks가 None인 경우 처리
            if masks is None:
                print("Warning: No masks found in segmentation result")
                # 마스크가 없어도 boxes는 있으므로 boxes만 처리
                for idx, box in enumerate(boxes):
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    class_name = model.names[class_id]

                    segment_info = {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": confidence,
                        "bbox": {
                            "x1": int(x1),
                            "y1": int(y1),
                            "x2": int(x2),
                            "y2": int(y2),
                        },
                        "mask_points": None,
                    }
                    segments.append(segment_info)
                    if class_id == 0:
                        person_count += 1
                continue

            # masks.data 확인
            if not hasattr(masks, "data") or masks.data is None:
                print("Warning: masks.data is None")
                continue

            print(f"Debug: Found {len(boxes)} boxes and {len(masks.data)} masks")

            # boxes와 masks를 함께 처리
            for idx, box in enumerate(boxes):
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # 클래스 이름 가져오기
                class_name = model.names[class_id]

                # 세그멘테이션 마스크 정보 가져오기 및 그리기
                mask_data = None

                # 마스크가 있는지 확인
                if idx < len(masks.data):
                    try:
                        # 마스크 데이터를 numpy 배열로 변환
                        mask = masks.data[idx].cpu().numpy()

                        # 마스크 shape 확인 및 처리
                        if len(mask.shape) == 3:
                            # (1, H, W) 또는 (C, H, W) 형태인 경우
                            if mask.shape[0] == 1:
                                mask = mask[0]
                            else:
                                # 첫 번째 채널 사용
                                mask = mask[0]
                        elif len(mask.shape) != 2:
                            # 예상치 못한 형태
                            print(
                                f"Warning: Unexpected mask shape: {mask.shape}, skipping"
                            )
                            continue

                        # 마스크 크기가 원본 이미지와 다르면 리사이즈
                        mask_height, mask_width = mask.shape[:2]
                        if mask_height != image_height or mask_width != image_width:
                            mask_resized = cv2.resize(
                                mask,
                                (image_width, image_height),
                                interpolation=cv2.INTER_LINEAR,
                            )
                        else:
                            mask_resized = mask

                        # 마스크를 이진화 (0 또는 1)
                        mask_binary = (mask_resized > 0.5).astype(np.uint8) * 255

                        # 마스크가 비어있지 않은지 확인
                        if np.sum(mask_binary) == 0:
                            print(
                                f"Warning: Empty mask for {class_name} at index {idx}"
                            )
                            continue

                        # 객체별 색상 선택
                        color = colors[class_id % len(colors)]

                        # 마스크 영역에 색상 적용 - 더 명확하게 보이도록
                        # 색상 마스크 생성
                        colored_mask = np.zeros_like(annotated_frame)
                        colored_mask[mask_binary > 0] = color

                        # 원본 이미지에 마스크 오버레이 (알파 블렌딩)
                        # alpha를 높여서 마스크가 더 명확하게 보이도록 함
                        alpha = 0.65  # 투명도 (0.0 ~ 1.0)
                        annotated_frame = cv2.addWeighted(
                            annotated_frame, 1.0 - alpha, colored_mask, alpha, 0
                        )

                        # 마스크 윤곽선 그리기 (더 진한 색상으로)
                        contours, _ = cv2.findContours(
                            mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                        )
                        if contours:
                            # 가장 큰 contour 선택
                            largest_contour = max(contours, key=cv2.contourArea)
                            # 윤곽선 그리기 (두께 4로 더 두껍게, 더 진한 색상)
                            # 윤곽선 색상을 더 진하게 만들기 위해 색상 조정
                            contour_color = tuple(
                                [min(255, c + 50) for c in color]
                            )  # 더 밝게
                            cv2.drawContours(
                                annotated_frame, [largest_contour], -1, contour_color, 4
                            )

                            # contour를 좌표 리스트로 변환
                            mask_data = largest_contour.reshape(-1, 2).tolist()

                            # 라벨 추가 (바운딩 박스 위에)
                            label = f"{class_name} {confidence:.2f}"
                            label_size, _ = cv2.getTextSize(
                                label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
                            )
                            label_x = int(x1)
                            label_y = int(y1) - 10 if int(y1) > 20 else int(y1) + 20

                            # 라벨 배경 그리기
                            cv2.rectangle(
                                annotated_frame,
                                (label_x, label_y - label_size[1] - 5),
                                (label_x + label_size[0], label_y + 5),
                                color,
                                -1,
                            )
                            # 라벨 텍스트 그리기
                            cv2.putText(
                                annotated_frame,
                                label,
                                (label_x, label_y),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (255, 255, 255),  # 흰색 텍스트
                                2,
                            )
                    except Exception as e:
                        print(f"Error processing mask at index {idx}: {e}")
                        continue

                segment_info = {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": {
                        "x1": int(x1),
                        "y1": int(y1),
                        "x2": int(x2),
                        "y2": int(y2),
                    },
                    "mask_points": mask_data,  # 세그멘테이션 마스크 좌표 (있을 경우)
                }

                segments.append(segment_info)

                # 사람(person, class_id=0) 카운트
                if class_id == 0:
                    person_count += 1

        # 결과 이미지 저장
        output_path = None
        if save_segment_path:
            # 디렉토리가 없으면 생성
            os.makedirs(os.path.dirname(save_segment_path), exist_ok=True)
            # 파일 저장 성공 여부 확인
            success = cv2.imwrite(save_segment_path, annotated_frame)
            if not success:
                raise Exception(f"이미지 저장 실패: {save_segment_path}")
            # 파일이 실제로 생성되었는지 확인
            if not os.path.exists(save_segment_path):
                raise Exception(f"파일이 생성되지 않음: {save_segment_path}")
            output_path = save_segment_path

        return {
            "success": True,
            "person_count": person_count,
            "total_segments": len(segments),
            "segments": segments,
            "output_path": output_path,
            "error": None,
        }

    except Exception as e:
        return {
            "success": False,
            "error": f"Segmentation 중 오류 발생: {str(e)}",
            "person_count": 0,
            "total_segments": 0,
            "segments": [],
            "output_path": None,
        }
