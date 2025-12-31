try:
    from ultralytics import YOLO
    import cv2

    print("hello yolo")
    print("YOLO is successfully installed!")
except ImportError:
    print("Error: YOLO (ultralytics) is not installed.")
    print("Please install it using: pip install ultralytics")
    exit(1)


if __name__ == "__main__":
    # YOLO 모델 로드 (기본 사전 학습된 모델)
    model = YOLO("yolo11n.pt")  # nano 버전 (가장 작고 빠름)

    # 기본 샘플 이미지로 추론 수행
    results = model("https://ultralytics.com/images/bus.jpg", show=False)

    # 결과 이미지 가져오기
    annotated_frame = results[0].plot()

    # 이미지 표시 (키 입력을 기다림 - 아무 키나 누르면 닫힘)
    cv2.imshow("hello yolo", annotated_frame)
    print("이미지를 보려면 창을 클릭하고 아무 키나 누르세요...")
    cv2.waitKey(0)  # 키 입력을 기다림 (0은 무한 대기)
    cv2.destroyAllWindows()

    print("YOLO 추론 완료!")
