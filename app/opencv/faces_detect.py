import cv2


class FaceDetect:
    def __init__(self):

        # 현재 파일의 디렉토리를 기준으로 data/opencv경로 설정
        self._cascade = "../data/opencv/haarcascade_frontalface_alt.xml"
        self._canboo = "../data/opencv/Ccanboo.jpg"

    
    def read_file(self):
        cascade = cv2.CascadeClassifier(self._cascade)
        img = cv2.imread(self._canboo)
        face = cascade.detectMultiScale(img, minSize=(50, 50))

        if len(face) == 0:
            print("얼굴을 찾을 수 없습니다.")
            quit()
        for idx, (x, y, w, h) in enumerate(face):
            print("얼굴인식 인덱스: ", idx)
            print("얼굴인식 좌표: ", x, y, w, h)
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.imwrite("Ccanboo-face.jpg", img)
        cv2.imshow("Ccanboo-face.jpg", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    face_detect = FaceDetect()
    face_detect.read_file()
