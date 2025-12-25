import cv2
import mediapipe as mp
import pyautogui
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Capture video from webcam
cap = cv2.VideoCapture(0)

# Gesture control variables
gesture = None
prev_gesture = None
gesture_delay = 1.0  # 1 second delay to avoid multiple triggers
last_gesture_time = time.time()
volume_up_active = False
volume_down_active = False
stable_gesture = None
stable_gesture_count = 0
stable_gesture_threshold = 5  # Number of frames a gesture must be stable to trigger

def recognize_gesture(hand_landmarks):
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    middle_pip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
    ring_pip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_PIP]
    pinky_pip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_PIP]

    # Finger folding detection
    index_folded = index_tip.y > index_pip.y
    middle_folded = middle_tip.y > middle_pip.y
    ring_folded = ring_tip.y > ring_pip.y
    pinky_folded = pinky_tip.y > pinky_pip.y

    # Prioritize gestures using elif to avoid overlaps
    if index_folded and middle_folded and ring_folded and pinky_folded:
        return "Fist"
    elif not index_folded and middle_folded and ring_folded and pinky_folded:
        return "Volume Up"
    elif not index_folded and not middle_folded and not ring_folded and pinky_folded:
        return "Volume Down"
    elif not index_folded and not middle_folded and ring_folded and pinky_folded:
        return "Swipe Right"
    elif index_folded and not middle_folded and not ring_folded and not pinky_folded:
        return "Swipe Left"
    elif not index_folded and not middle_folded and ring_folded and pinky_folded:
        return "Forward Video/Song"
    elif index_folded and middle_folded and not ring_folded and not pinky_folded:
        return "Back 5 secs"
    elif not index_folded and not middle_folded and not ring_folded and not pinky_folded:
        return "Forward 5 secs"
    return None

def perform_action(gesture):
    global volume_up_active, volume_down_active
    if gesture == "Fist":
        pyautogui.press('space')
        print("Action: Play/Pause")
    elif gesture == "Swipe Right":
        pyautogui.hotkey('shift', 'n')
        print("Action: Next Video/Song")
    elif gesture == "Swipe Left":
        pyautogui.hotkey('shift', 'p')
        print("Action: Previous Video/Song")
    elif gesture == "Volume Up":
        volume_up_active = True
        volume_down_active = False
    elif gesture == "Volume Down":
        volume_down_active = True
        volume_up_active = False
    elif gesture == "Forward Video/Song":
        pyautogui.press('right')
        print("Action: Forward Video/Song")
    elif gesture == "Forward 5 secs":
        pyautogui.press('right')
        print("Action: Forward 5 secs")
    elif gesture == "Back 5 secs":
        pyautogui.press('left')
        print("Action: Backward 5 secs")

def reset_volume_flags():
    global volume_up_active, volume_down_active
    volume_up_active = False
    volume_down_active = False

# Main loop
while True:
    success, img = cap.read()
    if not success:
        print("Failed to grab frame")
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    gesture = None
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            gesture = recognize_gesture(hand_landmarks)

        if gesture == stable_gesture:
            stable_gesture_count += 1
        else:
            stable_gesture = gesture
            stable_gesture_count = 0

        if stable_gesture_count >= stable_gesture_threshold:
            if stable_gesture and stable_gesture != prev_gesture:
                cv2.putText(img, f'Gesture: {stable_gesture}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                perform_action(stable_gesture)
                prev_gesture = stable_gesture
        else:
            cv2.putText(img, 'Gesture: None', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(img, 'No Hands Detected', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        reset_volume_flags()
        prev_gesture = None

    cv2.imshow("Hand Gesture Control - Press 'q' to Quit", img)

    if volume_up_active:
        pyautogui.press('volumeup')
    elif volume_down_active:
        pyautogui.press('volumedown')

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()