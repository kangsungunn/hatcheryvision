# CV Service 서버 실행 방법

## 문제 해결

`ERR_CONNECTION_REFUSED` 오류는 FastAPI 서버가 실행되지 않아서 발생합니다.

## 서버 실행 방법

### 1. 의존성 설치

```bash
cd cv.krodaay.site
pip install -r requirements.txt
```

### 2. 서버 실행

```bash
# 방법 1: Python으로 직접 실행
python main.py

# 방법 2: uvicorn으로 실행 (권장)
uvicorn main:app --host 0.0.0.0 --port 9008 --reload
```

### 3. 서버 확인

브라우저에서 다음 URL로 접속하여 서버가 정상 작동하는지 확인:

- **서비스 상태**: http://localhost:9008/
- **API 문서**: http://localhost:9008/docs
- **ReDoc**: http://localhost:9008/redoc

## 포트 변경

포트 9007이 transformerservice에 할당되어 있으므로 **9008**을 사용합니다.

포트를 변경하려면:
1. `main.py`의 포트 번호 수정
2. `www.kroaddy.site/app/upload/page.tsx`의 `apiUrl` 수정
3. 또는 환경 변수 `PORT=9009` 설정

## 주의사항

1. **YOLO 모델 파일 확인**: `app/yolo/yolo11n.pt` 파일이 존재하는지 확인
2. **디렉토리 생성**: `app/data/yolo/original/`과 `app/data/yolo/detection/` 디렉토리가 자동 생성됩니다
3. **의존성 설치**: `ultralytics`와 `opencv-python`이 제대로 설치되었는지 확인

## 문제 해결

### 포트가 이미 사용 중인 경우

```bash
# Windows에서 포트 사용 확인
netstat -ano | findstr :9008

# 프로세스 종료 (PID 확인 후)
taskkill /PID <PID번호> /F
```

### 모듈을 찾을 수 없는 경우

```bash
# 현재 디렉토리에서 실행
cd cv.krodaay.site
python main.py
```

### YOLO 모델 다운로드

모델 파일이 없으면 YOLO가 자동으로 다운로드하지만, 인터넷 연결이 필요합니다.

