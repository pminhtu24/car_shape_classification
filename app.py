import streamlit as st
import torch
import torchvision.models as models
import cv2
import numpy as np
import os

# Device configuration
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CLASS_NAMES_PATH = "data/classes.txt"
MODEL_PATH = "checkpoints/car_shape_classification_mobilenet_v3_large_imgsz256_bs1_20240325_v1.pt"

# Function to load class names from classes.txt
def load_class_names(file_path):
    try:
        if not os.path.exists(file_path):
            st.error(f"File {file_path} not found!")
            return []
        with open(file_path, 'r') as f:
            classes = [line.strip() for line in f.readlines()]
        return classes
    except Exception as e:
        st.error(f"Error loading class names: {str(e)}")
        return []


@st.cache_resource
def load_model(model_path):
    try:
        if not os.path.exists(model_path):
            st.error(f"Model file {model_path} not found!")
            return None
        model = models.mobilenet_v3_large(weights=None)
        num_classes = len(load_class_names(CLASS_NAMES_PATH))
        if num_classes == 0:
            raise ValueError("No classes found in classes.txt")
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, num_classes)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def normalize_image(image: np.ndarray) -> torch.Tensor:
    try:
        image = image.astype(np.float32) / 255.0
        # HWC -> CHW
        image = np.transpose(image, (2, 0, 1))
        # to tensor and add batch dimension
        image = torch.from_numpy(image).unsqueeze(0).to(DEVICE)
        return image
    except Exception as e:
        st.error(f"Error normalizing image: {str(e)}")
        return None

def preprocess_image(image):
    try:
        image = cv2.resize(image, (256, 256))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = normalize_image(image)
        return image
    except Exception as e:
        st.error(f"Error preprocessing image: {str(e)}")
        return None

def predict(image, model, class_names):
    try:
        if image is None or model is None:
            return None, None
        with torch.no_grad():
            outputs = model(image)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            predicted_class = class_names[predicted.item()]
            confidence_score = confidence.item() * 100
        return predicted_class, confidence_score
    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")
        return None, None

# Streamlit app
def main():
    st.title("Car Shape Classifier")
    st.write("Upload an image of a vehicle to classify its shape using a fine-tuned MobileNetV3 model.")

    # Load class names and model
    class_names = load_class_names(CLASS_NAMES_PATH)
    model = load_model(MODEL_PATH)

    if not class_names:
        st.error("Failed to load class names. Check classes.txt file.")
        return
    if model is None:
        st.error("Failed to load model. Check model.pt file.")
        return

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        try:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if image is None:
                st.error("Invalid image file!")
                return
        except Exception as e:
            st.error(f"Error reading image: {str(e)}")
            return

        # Display uploaded image
        st.image(image, caption='Uploaded Image', channels="BGR")

        # Preprocess and predict
        input_tensor = preprocess_image(image)
        if input_tensor is None:
            return

        predicted_class, confidence = predict(input_tensor, model, class_names)
        if predicted_class is None:
            return

        st.write(f"**Predicted Car Shape:** {predicted_class}")
        st.write(f"**Confidence:** {confidence:.2f}%")

if __name__ == "__main__":
    main()