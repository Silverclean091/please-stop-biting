import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def main():
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path="models/hand_landmarker.task"
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
    )

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        print("손 인식 모델을 불러왔습니다.")
        cap = cv2.VideoCapture(0)
        try:
            if not cap.isOpened():
                print("카메라를 열 수 없습니다.")
                return
            
            print("카메라 연결에 성공했습니다.")
            print("미리보기 창에서 ESC를 누르면 종료됩니다.")

            while True:
                ret, frame = cap.read()
                if not ret:
                    print("카메라 프레임을 읽을 수 없습니다.")
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )
                result = landmarker.detect(image)
                hand_count = len(result.hand_landmarks)
                cv2.putText(
                    frame,                      # 글자를 그릴 이미지
                    f"Hands: {hand_count}",     # 표시할 문자열
                    (20, 40),                   # 글자 시작 위치: x, y  
                    cv2.FONT_HERSHEY_SIMPLEX,   # 글꼴
                    1, (0, 255, 0), 2,          # 글자 크기 배율, RGB 색상, 선 두께
                )

                cv2.imshow("please-stop-biting", frame)
                key = cv2.waitKey(1)
                if key == 27:  # ESC 키를 누르면 종료
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("카메라 연결을 해제했습니다.")

if __name__ == "__main__":
    main()