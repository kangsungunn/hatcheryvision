import cv2


class LenaModel:
    def __init__(self):
        # 현재 파일의 디렉토리를 기준으로 data/opencv경로 설정
        self._cascade = "../data/opencv/haarcascade_frontalface_alt.xml"
        self._lena = "../data/opencv/lena.jpg"

    def read_file(self):
        cascade = cv2.CascadeClassifier(self._cascade)
        img = cv2.imread(self._lena)
        face = cascade.detectMultiScale(img, minSize=(50, 50))

        if len(face) == 0:
            print("얼굴을 찾을 수 없습니다.")
            quit()
        for idx, (x, y, w, h) in enumerate(face):
            print("얼굴인식 인덱스: ", idx)
            print("얼굴인식 좌표: ", x, y, w, h)

        # execute 메서드 호출하여 얼굴 영역만 흑백 처리
        self.execute(img, face)



    def execute(self, img, face):
        """
        얼굴 영역만 흑백 처리하는 메서드

        Args:
            img: 원본 이미지
            face: 검출된 얼굴 좌표 배열
        """
        for idx, (x, y, w, h) in enumerate(face):
            # 얼굴 영역만 추출
            face_roi = img[y : y + h, x : x + w]
            # 얼굴 영역을 흑백으로 변환
            face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            # 흑백을 다시 BGR로 변환 (3채널로 맞추기 위해)
            face_gray_bgr = cv2.cvtColor(face_gray, cv2.COLOR_GRAY2BGR)
            # 원본 이미지의 얼굴 영역을 흑백으로 교체
            img[y : y + h, x : x + w] = face_gray_bgr

            # 사각형 그리기 (선택사항 - 원하면 유지)
            # cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)

        cv2.imwrite("lena-face.jpg", img)
        cv2.imshow("lena-face.jpg", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    lena = LenaModel()
    lena.read_file()
