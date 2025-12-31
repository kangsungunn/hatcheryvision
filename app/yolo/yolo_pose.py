"""
YOLO Pose Estimation 모듈
이미지에서 사람의 포즈를 추정하고 결과를 반환하는 함수

주의: 이 모듈은 EC2 역할(yolo 폴더)에서 실행되며,
결과물 저장 경로는 호출하는 쪽에서 지정해야 합니다.
일반적으로 S3 역할(data/yolo/pose/)에 저장되어야 합니다.
"""

try:
    from ultralytics import YOLO
    import cv2
    import os
    from typing import Dict, Optional
except ImportError as e:
    print(f"Error: 필요한 라이브러리가 설치되지 않았습니다. {e}")
    print("Please install it using: pip install ultralytics opencv-python")
    raise


def estimate_pose(
    image_path: str,
    model_path: str = "yolo11n.pt",
    confidence_threshold: float = 0.25,
    save_pose_path: Optional[str] = None,
) -> Dict:
    """
    이미지에서 사람의 포즈를 추정하는 함수

    Args:
        image_path: 원본 이미지 파일 경로
        model_path: YOLO 모델 파일 경로 (기본값: yolo11n.pt)
        confidence_threshold: 신뢰도 임계값 (기본값: 0.25)
        save_pose_path: 포즈 추정 결과 이미지를 저장할 경로 (None이면 저장하지 않음)

    Returns:
        Dict: 포즈 추정 결과 정보
        {
            "person_count": int,  # 검출된 사람 수
            "total_poses": int,  # 총 포즈 추정 수
            "poses": List[Dict],  # 포즈 추정된 객체 정보 리스트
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
            "total_poses": 0,
            "poses": [],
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
                "total_poses": 0,
                "poses": [],
                "output_path": None,
            }

        image_height, image_width = image.shape[:2]

        # YOLO 모델 로드 및 포즈 추정 수행
        model = YOLO(model_path)
        # task='pose'로 포즈 추정 모드로 실행
        # verbose=False로 출력 최소화
        results = model.predict(
            image_path,
            task="pose",
            conf=confidence_threshold,
            show=False,
            verbose=False,
        )

        # 원본 이미지 복사 (포즈 추정 결과를 그릴 이미지)
        annotated_frame = image.copy()

        # 포즈 추정된 객체 정보 수집
        person_count = 0
        poses = []

        for result in results:
            boxes = result.boxes
            keypoints = result.keypoints  # 포즈 키포인트

            # boxes와 keypoints가 모두 있는지 확인
            if boxes is None or len(boxes) == 0:
                print("Warning: No boxes detected")
                continue

            # keypoints가 None인 경우 처리
            if keypoints is None:
                print("Warning: No keypoints found in pose estimation result")
                # keypoints가 없어도 boxes는 있으므로 boxes만 처리
                for idx, box in enumerate(boxes):
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    class_name = model.names[class_id]

                    pose_info = {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": confidence,
                        "bbox": {
                            "x1": int(x1),
                            "y1": int(y1),
                            "x2": int(x2),
                            "y2": int(y2),
                        },
                        "keypoints": None,
                    }
                    poses.append(pose_info)
                    if class_id == 0:
                        person_count += 1
                continue

            # keypoints.data 확인
            if not hasattr(keypoints, "data") or keypoints.data is None:
                print("Warning: keypoints.data is None")
                continue

            print(
                f"Debug: Found {len(boxes)} boxes and {len(keypoints.data)} keypoints"
            )

            # boxes와 keypoints를 함께 처리
            for idx, box in enumerate(boxes):
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # 클래스 이름 가져오기
                class_name = model.names[class_id]

                # 포즈 키포인트 정보 가져오기 및 그리기
                keypoints_data = None

                # 키포인트가 있는지 확인
                if idx < len(keypoints.data):
                    try:
                        # 키포인트 데이터를 numpy 배열로 변환
                        kpts = keypoints.data[idx].cpu().numpy()

                        # 키포인트 shape 확인 및 처리
                        # YOLO pose keypoints는 보통 (num_keypoints, 3) 형태
                        # 3은 (x, y, confidence)를 의미
                        if len(kpts.shape) == 2 and kpts.shape[1] >= 2:
                            # 키포인트 좌표 추출
                            keypoints_list = []
                            for kpt in kpts:
                                if len(kpt) >= 2:
                                    x, y = float(kpt[0]), float(kpt[1])
                                    conf = float(kpt[2]) if len(kpt) > 2 else 1.0
                                    # 유효한 키포인트만 추가 (confidence > 0)
                                    if conf > 0:
                                        keypoints_list.append(
                                            {
                                                "x": int(x),
                                                "y": int(y),
                                                "confidence": conf,
                                            }
                                        )
                                        # 키포인트 그리기 (원으로 표시)
                                        cv2.circle(
                                            annotated_frame,
                                            (int(x), int(y)),
                                            5,
                                            (0, 255, 0),  # 초록색
                                            -1,
                                        )

                            # 스켈레톤 연결선 그리기 (COCO 포맷 기준)
                            # COCO 포즈 키포인트 순서: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles
                            if len(keypoints_list) >= 17:  # COCO 포즈는 17개 키포인트
                                # 연결할 키포인트 쌍 (COCO 포즈 스켈레톤)
                                skeleton = [
                                    (0, 1),
                                    (0, 2),  # nose to eyes
                                    (1, 3),
                                    (2, 4),  # eyes to ears
                                    (5, 6),  # shoulders
                                    (5, 7),
                                    (7, 9),  # left arm
                                    (6, 8),
                                    (8, 10),  # right arm
                                    (11, 12),  # hips
                                    (11, 13),
                                    (13, 15),  # left leg
                                    (12, 14),
                                    (14, 16),  # right leg
                                    (5, 11),
                                    (6, 12),  # torso
                                ]

                                for start_idx, end_idx in skeleton:
                                    if (
                                        start_idx < len(keypoints_list)
                                        and end_idx < len(keypoints_list)
                                        and keypoints_list[start_idx]["confidence"] > 0
                                        and keypoints_list[end_idx]["confidence"] > 0
                                    ):
                                        start_pt = (
                                            keypoints_list[start_idx]["x"],
                                            keypoints_list[start_idx]["y"],
                                        )
                                        end_pt = (
                                            keypoints_list[end_idx]["x"],
                                            keypoints_list[end_idx]["y"],
                                        )
                                        cv2.line(
                                            annotated_frame,
                                            start_pt,
                                            end_pt,
                                            (0, 255, 0),  # 초록색 선
                                            2,
                                        )

                            keypoints_data = keypoints_list

                            # 바운딩 박스 그리기
                            cv2.rectangle(
                                annotated_frame,
                                (int(x1), int(y1)),
                                (int(x2), int(y2)),
                                (0, 255, 0),  # 초록색
                                2,
                            )

                            # 라벨 추가
                            label = f"{class_name} {confidence:.2f}"
                            label_size, _ = cv2.getTextSize(
                                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                            )
                            label_x = int(x1)
                            label_y = int(y1) - 10 if int(y1) > 20 else int(y1) + 20

                            # 라벨 배경 그리기
                            cv2.rectangle(
                                annotated_frame,
                                (label_x, label_y - label_size[1] - 5),
                                (label_x + label_size[0], label_y + 5),
                                (0, 255, 0),  # 초록색
                                -1,
                            )
                            # 라벨 텍스트 그리기
                            cv2.putText(
                                annotated_frame,
                                label,
                                (label_x, label_y),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (255, 255, 255),  # 흰색 텍스트
                                2,
                            )

                    except Exception as e:
                        print(f"Error processing keypoints at index {idx}: {e}")
                        continue

                pose_info = {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": {
                        "x1": int(x1),
                        "y1": int(y1),
                        "x2": int(x2),
                        "y2": int(y2),
                    },
                    "keypoints": keypoints_data,  # 포즈 키포인트 좌표 (있을 경우)
                }

                poses.append(pose_info)

                # 사람(person, class_id=0) 카운트
                if class_id == 0:
                    person_count += 1

        # 결과 이미지 저장
        output_path = None
        if save_pose_path:
            # 디렉토리가 없으면 생성
            os.makedirs(os.path.dirname(save_pose_path), exist_ok=True)
            # 파일 저장 성공 여부 확인
            success = cv2.imwrite(save_pose_path, annotated_frame)
            if not success:
                raise Exception(f"이미지 저장 실패: {save_pose_path}")
            # 파일이 실제로 생성되었는지 확인
            if not os.path.exists(save_pose_path):
                raise Exception(f"파일이 생성되지 않음: {save_pose_path}")
            output_path = save_pose_path

        return {
            "success": True,
            "person_count": person_count,
            "total_poses": len(poses),
            "poses": poses,
            "output_path": output_path,
            "error": None,
        }

    except Exception as e:
        return {
            "success": False,
            "error": f"Pose estimation 중 오류 발생: {str(e)}",
            "person_count": 0,
            "total_poses": 0,
            "poses": [],
            "output_path": None,
        }
