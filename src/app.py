import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tempfile
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATHS = {
    "DenseNet121": BASE_DIR / "models" / "best_brain_densenet121.pth",
    "VGG16": BASE_DIR / "models" / "best_brain_tumor_vgg16.pth",
    "EfficientNetB0": BASE_DIR / "models" / "best_brain_tumor_EfficientNet.pth",
}

# ==========================================
# CONFIG
# ==========================================
st.set_page_config(page_title="Brain Tumor Classification", layout="wide")

device = 'cuda' if torch.cuda.is_available() else 'cpu'
class_names = ['Glioma', 'Meningioma', 'No_tumor', 'Pituitary']

data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    )
])

# ==========================================
# PREDICT + GRADCAM
# ==========================================
def predict_and_gradcam(model, image_path, target_layer):
    model.eval()
    model.to(device)

    # Load image
    image_pil = Image.open(image_path).convert('RGB')
    input_tensor = data_transforms(image_pil).unsqueeze(0).to(device)

    img_cv = cv2.imread(image_path)
    img_cv = cv2.resize(img_cv, (224, 224))
    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    img_float = np.float32(img_rgb) / 255.0

    # Predict
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(probs, 1)

    pred_class = class_names[pred_idx.item()]
    conf_score = confidence.item() * 100

    # Grad-CAM
    cam = GradCAM(model=model, target_layers=[target_layer])
    targets = [ClassifierOutputTarget(pred_idx.item())]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
    cam_image = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)

    return img_rgb, cam_image, pred_class, conf_score


# ==========================================
# LOAD MODEL
# ==========================================
def load_model(choice, weights_path):
    state_dict = torch.load(weights_path, map_location=device)

    # -------- DenseNet --------
    if choice == "DenseNet121":
        model = models.densenet121(weights=None)
        num_ftrs = model.classifier.in_features

        hidden_size = state_dict['classifier.0.weight'].shape[0]
        final_classes = state_dict['classifier.3.bias'].shape[0]

        model.classifier = nn.Sequential(
            nn.Linear(num_ftrs, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_size, final_classes)
        )

        model.load_state_dict(state_dict)
        target_layer = model.features[-1]

    # -------- VGG16 --------
    elif choice == "VGG16":
        vgg = models.vgg16(weights=None)
        model = nn.Sequential(
            vgg.features,
            vgg.avgpool,
            nn.Flatten(),
            nn.Linear(25088, 4096),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(4096, 256),
            nn.ReLU(),
            nn.Linear(256, 4)
        )

        model.load_state_dict(state_dict)
        target_layer = model[0][-1]

    # -------- EfficientNet --------
    else:
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features

        model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 4)
        )

        model.load_state_dict(state_dict)
        target_layer = model.features[-1]

    return model, target_layer


# ==========================================
# STREAMLIT UI
# ==========================================
st.title("🧠 Brain Tumor Classification with Grad-CAM")

st.sidebar.header("⚙️ Cấu hình")

st.sidebar.header("⚙️ Model Selection")

model_choice = st.sidebar.selectbox(
    "Chọn model để test",
    list(MODEL_PATHS.keys())
)

weights_path = MODEL_PATHS[model_choice]


uploaded_file = st.file_uploader(
    "📤 Upload ảnh MRI (.jpg / .png)", 
    type=["jpg", "png", "jpeg"]
)

run_btn = st.button("🚀 Run Prediction")

# ==========================================
# RUN
# ==========================================
if run_btn:
    if uploaded_file is None:
        st.warning("⚠️ Vui lòng upload ảnh MRI")
    else:
        with st.spinner("⏳ Đang dự đoán..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                tmp.write(uploaded_file.read())
                img_path = tmp.name

            try:
                model, target_layer = load_model(model_choice, weights_path)

                img, cam_img, pred, conf = predict_and_gradcam(
                    model, img_path, target_layer
                )

                col1, col2 = st.columns(2)
                with col1:
                    st.image(img, caption="Ảnh gốc", use_container_width=True)
                with col2:
                    st.image(cam_img, caption="Grad-CAM", use_container_width=True)

                st.success(
                    f"🧠 **Model:** {model_choice}  \n"
                    f"📌 **Prediction:** {pred}  \n"
                    f"🎯 **Confidence:** {conf:.2f}%"
                )

            except Exception as e:
                st.error(f"❌ Lỗi: {e}")
            finally:
                os.remove(img_path)
