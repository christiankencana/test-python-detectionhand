# py -3.11 test2.py
import cv2
import mediapipe as mp

def detect_hand_mediapipe():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )
    mp_draw = mp.solutions.drawing_utils

    print("Deteksi tangan dan gesture dengan MediaPipe. Tekan 'q' untuk keluar.")

    prev_hand_positions = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                # Ambil koordinat tengah telapak tangan (landmark 9)
                x = int(hand_landmarks.landmark[9].x * frame.shape[1])
                y = int(hand_landmarks.landmark[9].y * frame.shape[0])
                cv2.putText(frame, "Hand Detected", (x-40, y-20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Motion detection: cek perpindahan landmark 9
                prev_hand_positions.append((x, y))
                if len(prev_hand_positions) > 2:
                    dx = prev_hand_positions[-1][0] - prev_hand_positions[-2][0]
                    dy = prev_hand_positions[-1][1] - prev_hand_positions[-2][1]
                    if abs(dx) > 20 or abs(dy) > 20:
                        cv2.putText(frame, "Hand Motion Detected", (x-40, y+30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    if len(prev_hand_positions) > 10:
                        prev_hand_positions.pop(0)

        cv2.imshow("Hand Detection (MediaPipe)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Deteksi tangan dihentikan.")

if __name__ == "__main__":
    detect_hand_mediapipe()