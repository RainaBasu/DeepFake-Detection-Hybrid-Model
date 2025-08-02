import streamlit as st
import cv2
import numpy as np
from keras.models import load_model
from keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.efficientnet import preprocess_input
import tempfile
import os
from PIL import Image

# Load your trained model
model = load_model('/Users/rainabaasu/Downloads/deepfakeeinceptionv3.h5')

# Streamlit title and description
st.title("Deepfake Detection")
st.write("Upload a video to check if it's fake or real.")

# File uploader for video input
video_file = st.file_uploader("Upload Video", type=["mp4", "mov", "avi"])

# Function to crop faces from frames
def crop_face_from_frame(frame):
    # Load pre-trained face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    face_imgs = []
    for (x, y, w, h) in faces:
        face = frame[y:y + h, x:x + w]
        face = cv2.resize(face, (224, 224))
        face = img_to_array(face)
        face = preprocess_input(face)
        face_imgs.append(face)
    return face_imgs

# Function to save frames for viewing
def save_frame(frame, frame_number, output_dir):
    output_path = os.path.join(output_dir, f"frame_{frame_number}.jpg")
    cv2.imwrite(output_path, frame)
    return output_path

# Video processing and model prediction
if video_file is not None:
    # Create a temporary directory to store frames
    with tempfile.TemporaryDirectory() as output_dir:
        # Save the video to a temporary file
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(video_file.read())

        # Load the video with OpenCV
        video_capture = cv2.VideoCapture(tfile.name)
        frames = []
        labels = []
        frame_number = 0

        while True:
            success, frame = video_capture.read()
            if not success:
                break

            # Crop faces from the frame
            face_imgs = crop_face_from_frame(frame)
            if face_imgs:
                for face in face_imgs:
                    face = np.expand_dims(face, axis=0)  # Add batch dimension
                    prediction = model.predict(face)
                    label = "Fake" if prediction[0][0] > 0.5 else "Real"
                    labels.append(label)
                
                # Save the frame for review
                frame_path = save_frame(frame, frame_number, output_dir)
                frames.append(frame_path)
                frame_number += 1

        # Determine final classification by majority voting
        final_label = max(set(labels), key=labels.count)
        st.write(f"Final Prediction: {final_label}")

        # Display saved frames
        st.write("Review Frames with Detected Faces:")
        for frame_path in frames:
            st.image(Image.open(frame_path), caption=f"Frame {frames.index(frame_path)}", use_column_width=True)
