import cv2
import numpy as np
import tensorflow as tf

# Load the trained model
print("Loading model...")
model = tf.keras.models.load_model('camera_tampering_model.h5')

# The classes you trained on (alphabetical order from datasets)
classes = ['normal', 'tampered']

# Open webcam (0 is usually the default laptop camera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Webcam opened. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    # Preprocess the frame for the model
    # Model expects (224, 224, 3)
    resized_frame = cv2.resize(frame, (224, 224))
    
    # Keras models expect a batch dimension: (1, 224, 224, 3)
    input_frame = np.expand_dims(resized_frame, axis=0)
    
    # Predict
    predictions = model.predict(input_frame, verbose=0)
    class_idx = np.argmax(predictions[0])
    confidence = predictions[0][class_idx]
    
    label = classes[class_idx]
    
    # Draw logic on the image
    color = (0, 255, 0) if label == 'normal' else (0, 0, 255)
    text = f"{label.upper()} ({confidence*100:.1f}%)"
    
    cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    
    # Show the webcam feed
    cv2.imshow('Camera Tampering Detection', frame)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
