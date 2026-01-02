Brain Tumor Classification System
=================================

**Deep Learning-based MRI Analysis with Explainable AI (Grad-CAM)**

* * * * *

1\. Overview
------------

This project presents a complete deep learning system for **brain tumor classification from MRI images**. The system automatically classifies MRI scans into four clinical categories and provides **visual explanations** of model predictions using **Grad-CAM**, enhancing transparency and trustworthiness in medical AI applications.

### Classification Categories

-   **Glioma Tumor**

-   **Meningioma Tumor**

-   **Pituitary Tumor**

-   **No Tumor (Healthy Brain)**

The project is developed as part of a **Data Analytics for Life Science / Medical Imaging** track, focusing on both **model performance** and **explainability**.

* * * * *

2\. Dataset
-----------

**Source**: Brain Tumor MRI Dataset (Kaggle)

The dataset consists of MRI brain scans collected from multiple sources and labeled into four tumor categories.

* * * * *
3\. Model Architectures
-----------------------

Three levels of models were implemented and compared:

### 3.1 Baseline CNN

-   Simple convolutional architecture

-   2 convolutional blocks + fully connected layers

-   Dropout for regularization

-   ~1.2 million parameters

Purpose: Provide a reference baseline for comparison.

* * * * *

### 3.2 Transfer Learning -- EfficientNetB0

-   Pre-trained on ImageNet

-   Feature extractor + fine-tuning

-   Global Average Pooling + Dense layers

-   ~4.0 million parameters

This model achieved the **best overall performance**.

* * * * *

### 3.3 Custom Advanced CNN

-   Residual connections for improved gradient flow

-   Squeeze-and-Excitation (SE) attention blocks

-   Batch normalization for stable training

-   ~2.5 million parameters

Designed to balance performance and model complexity.
* * * * *


4\. Explainable AI (Grad-CAM)
-----------------------------

Grad-CAM is used to visualize the regions of MRI images that most influence the model's predictions.

**Process**:

1.  Compute gradients of the predicted class with respect to the final convolutional layer

2.  Weight feature maps by gradient importance

3.  Generate heatmaps overlaid on original MRI images

The visualizations show that the model focuses on clinically relevant tumor regions, improving interpretability and trust.

* * * * *

5\. Deployment
--------------

The trained models are deployed using a **Streamlit web application** that allows:

-   MRI image upload

-   Real-time prediction

-   Grad-CAM visualization for each prediction

Run the application:

`streamlit run app.py`

* * * * *

6\. Project Structure
----------------------

`Brain_Tumor_Project/
├── models/
├── notebooks/
│   ├── brain_tumor_classification_with_3_models.ipynb
├── src/
│   └── app.py
├── requirements.txt
└── README.md`

* * * * *

7. References
---------------

1.  Nickparvar, M. (2021). *Brain Tumor MRI Dataset*. Kaggle

2.  Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks*

3.  Tan & Le (2019). *EfficientNet: Rethinking Model Scaling*

4.  He et al. (2015). *Deep Residual Learning for Image Recognition*

5.  Bhuvaji, S., Kadam, A., Bhumkar, P., Dedge, S., & Kanchan, S. (2020). *Brain Tumor Classification (MRI)*. Kaggle. Retrieved from https://github.com/SartajBhuvaji/Brain-Tumor-Classification-Using-Deep-Learning-Algorithms

6.  Kadam, A., Bhuvaji, S., & Deshpande, S. (2021). Brain tumor classification using deep learning algorithms. *Int. J. Res. Appl. Sci. Eng. Technol*, 9, 417–426.
* * * * *

8\. Author
-----------

**Tran Cong Quoc Huy**\
Senior Student -- Data Science

* * * * *

Disclaimer
----------

This system is developed for **educational and research purposes only** and must not be used for clinical diagnosis without professional medical validation.