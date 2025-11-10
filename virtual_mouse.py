import cv2
import mediapipe as mp
import pyautogui

# Initialize mediapipe hands
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Get screen size
screen_w, screen_h = pyautogui.size()

# Start webcam
cap = cv2.VideoCapture(0)

# Use MediaPipe Hands with reasonable confidences
with mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
) as hands:
    while True:
        success, frame = cap.read()
        if not success:
            break

        # Flip frame for mirror view and convert to RGB
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame to find hand landmarks
        result = hands.process(rgb_frame)
        frame_h, frame_w, _ = frame.shape

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                # Draw landmarks
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Get coordinates of index and thumb tips
                index_tip = hand_landmarks.landmark[8]
                thumb_tip = hand_landmarks.landmark[4]

                x = int(index_tip.x * frame_w)
                y = int(index_tip.y * frame_h)
                screen_x = screen_w / frame_w * x
                screen_y = screen_h / frame_h * y

                # Move mouse
                pyautogui.moveTo(screen_x, screen_y)

                # Draw markers
                cv2.circle(frame, (x, y), 10, (0, 255, 255), -1)
                thumb_x = int(thumb_tip.x * frame_w)
                thumb_y = int(thumb_tip.y * frame_h)
                cv2.circle(frame, (thumb_x, thumb_y), 10, (255, 0, 0), -1)

                # Measure distance between tips for click gesture
                distance = ((thumb_x - x)**2 + (thumb_y - y)**2) ** 0.5
                if distance < 40:
                    pyautogui.click()
                    pyautogui.sleep(0.25)
                    cv2.putText(frame, "Click!", (x, y - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        cv2.imshow("Virtual Mouse", frame)

        # Quit when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
