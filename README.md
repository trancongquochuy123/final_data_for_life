# 🧠 Brain Tumor Classification System

Deep Learning-based MRI Analysis with Explainable AI (Grad-CAM)

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)

---

## 🎯 Overview

This project implements a complete Brain Tumor Classification system using Deep Learning. The system classifies MRI scans into 4 categories:

1. **Glioma** - Malignant tumor from glial cells
2. **Meningioma** - Tumor arising from meninges
3. **Pituitary** - Tumor in pituitary gland
4. **No Tumor** - Healthy brain tissue

## 📊 Dataset

**Source**: [Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

### Dataset Statistics

| Class        | Training | Validation | Test  | Total |
|-------------|----------|------------|-------|-------|
| Glioma      | ~900     | ~200       | ~100  | ~1200 |
| Meningioma  | ~900     | ~200       | ~100  | ~1200 |
| No Tumor    | ~1000    | ~220       | ~110  | ~1330 |
| Pituitary   | ~900     | ~200       | ~100  | ~1200 |
| **TOTAL**   | **3700** | **820**    | **410**| **4930** |

**Data Split**: 70% Train | 20% Validation | 10% Test

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for training)
- 8GB+ RAM

### Step 1: Clone Repository

```bash
git clone https://github.com/trancongquochuy123/final_data_for_life
cd brain-tumor-project
```

### Step 2: Create Virtual Environment

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR
venv\Scripts\activate  # Windows

# Using conda
conda create -n brain_tumor
conda activate brain_tumor
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download Dataset

1. Download from [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
2. Extract to `data/` folder:

```
data/
├── glioma/
├── meningioma/
├── notumor/
└── pituitary/
```

---

## 💻 Usage
### 1. Run Streamlit App

```bash
streamlit run app.py
```

App will open at `http://localhost:8501`

---

## 🛠️ Technical Details

### Data Preprocessing

1. **Cleaning**: Remove corrupted images
2. **Resizing**: 224×224 pixels (standard for transfer learning)
3. **Normalization**: Pixel values scaled to [0, 1]
4. **Augmentation**: Rotation (±15°), Zoom (±10%), Flip

### Explainable AI (Grad-CAM)

Grad-CAM generates visual explanations by:
1. Computing gradients of predicted class w.r.t. last conv layer
2. Weighting feature maps by gradient importance
3. Creating heatmap overlay on original image

---

## 📚 References

1. **Dataset**: Nickparvar, M. (2021). Brain Tumor MRI Dataset. Kaggle.
2. **Grad-CAM**: Selvaraju et al. (2017). Grad-CAM: Visual Explanations from Deep Networks
3. **EfficientNet**: Tan & Le (2019). EfficientNet: Rethinking Model Scaling
4. **ResNet**: He et al. (2015). Deep Residual Learning for Image Recognition
5.  Bhuvaji, S., Kadam, A., Bhumkar, P., Dedge, S., & Kanchan, S. (2020). *Brain Tumor Classification (MRI)*. Kaggle. Retrieved from https://github.com/SartajBhuvaji/Brain-Tumor-Classification-Using-Deep-Learning-Algorithms
6.  Kadam, A., Bhuvaji, S., & Deshpande, S. (2021). Brain tumor classification using deep learning algorithms. *Int. J. Res. Appl. Sci. Eng. Technol*, 9, 417–426.
---

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Deep Learning Course Instructor
- Kaggle community for dataset
- TensorFlow & Streamlit teams

---

**⚠️ Medical Disclaimer**: This system is for educational and research purposes only. Always consult qualified healthcare professionals for medical diagnosis and treatment.

---

Made with ❤️ and 🧠 using TensorFlow & Streamlit