import cv2
import numpy as np
import tensorflow as tf

# configuration & load model
MODEL_PATH = 'C:/Users/shiva/Emotion/models/resnet_model_1.keras'
MODEL_NAME = "ResNet "
BENCHMARK_ACCURACY = "81%"
REQUESTED_IMG_SIZE = (224, 224) # important: 64x64 for cnn. change to (224, 224) for resnet/mobilenet/efficientnet

HAAR_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

print(f"Loading {MODEL_NAME}... (This may take a few seconds)")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# load opencv face detector
face_classifier = cv2.CascadeClassifier(HAAR_CASCADE_PATH)

# our 5 target classes exactly matching colab alphabetical order
EMOTION_LABELS = ['Angry', 'Happy', 'Neutral', 'Sad', 'Surprise']

# stress detection logic
def determine_stress(emotion):
    """
    Maps detected emotion to a stress level.
    """
    if emotion in ['Angry', 'Sad']:
        return "Stressed", (0, 0, 255) # Red Color
    elif emotion in ['Surprise']:
        return "Elevated", (0, 165, 255) # Orange Color
    elif emotion in ['Happy']:
        return "Low Stress", (255, 0, 0) # Blue Color
    else: # neutral
        return "Normal", (0, 255, 0) # Green Color

# main webcam loop
cap = cv2.VideoCapture(0) # 0 is usually your laptop's built-in webcam

print("Starting Webcam. Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    # flip the frame to act like a mirror
    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # --- draw model metrics on screen ---
    text_info = f"Active Model: {MODEL_NAME} | Accuracy: {BENCHMARK_ACCURACY}"
    cv2.putText(frame, text_info, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    # ------------------------------------
    
    # detect faces in the frame
    faces = face_classifier.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    
    for (x, y, w, h) in faces:
        # extract the face region of interest (roi)
        roi_color = frame[y:y+h, x:x+w]
        
        try:
            # preprocess the face using dynamic target size
            roi_resized = cv2.resize(roi_color, REQUESTED_IMG_SIZE)
            roi_expanded = np.expand_dims(roi_resized, axis=0) # add batch dimension
            
            # predict
            predictions = model.predict(roi_expanded, verbose=0)[0]
            max_index = np.argmax(predictions)
            predicted_emotion = EMOTION_LABELS[max_index]
            confidence = predictions[max_index]
            
            # get stress mapping
            stress_level, color = determine_stress(predicted_emotion)
            
            # draw ui on webcam feed
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # emotion text
            text_emotion = f"Emotion: {predicted_emotion} ({confidence*100:.1f}%)"
            cv2.putText(frame, text_emotion, (x, y - 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # stress level text
            text_stress = f"State: {stress_level}"
            cv2.putText(frame, text_stress, (x, y - 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        
        except Exception as e:
            pass # ignore frames where resizing/prediction fails

    # display window
    cv2.imshow('ExamFace - Emotion & Stress Monitor', frame)
    
    # press 'q' to break out of the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
