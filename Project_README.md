# Vehicle Image Classification (Deep Learning)

## Overview

This project implements an end-to-end deep learning pipeline for vehicle image classification.
The goal was to build a production-ready, well-structured, and explainable image classification system using PyTorch.

The complete workflow includes:

- Dataset analysis
- Dataset cleaning
- Data preprocessing
- Model training and experimentation
- Evaluation using multiple metrics
- ONNX model export
- ONNX verification and inference
- Final reporting

The project is designed to be modular, reproducible, and interview-ready.

---

## Project Objective

The dataset contains images of different vehicle categories such as cars, buses, trucks, motorcycles, rickshaws, etc.

The objectives of this project were:

- Handle real-world dataset issues (imbalance, low quality images)
- Train a deep learning model for vehicle classification
- Evaluate the model using proper metrics
- Export the trained model to ONNX format
- Verify that the ONNX model runs correctly
- Document the entire process clearly

---

## Technology Stack

### Core Libraries

- Python
- PyTorch
- Torchvision
- ONNX
- ONNX Runtime

### Supporting Libraries

- CleanVision (dataset cleaning)
- NumPy
- Pandas
- OpenCV
- Matplotlib
- Seaborn
- scikit-learn
- tqdm

---

## Project Folder Structure

vehicle-image-classification/
│
├── configs/
│
├── data/
│   ├── raw/                 # Original dataset
│   ├── cleaned/             # Cleaned dataset
│   └── splits/
│
├── src/
│   ├── data/
│   │   ├── data_analysis.py
│   │   ├── data_cleaning.py
│   │   └── dataset.py
│   │
│   ├── models/
│   │   └── classifier.py
│   │
│   ├── training/
│   │   ├── train.py
│   │   └── evaluate.py
│   │
│   ├── inference/
│   │
│   └── utils/
│
├── scripts/
│   ├── count_dataset.py
│   ├── export_onnx.py
│   ├── verify_model.py
│   └── plot_training_curves.py
│
├── outputs/
│   ├── models/
│   ├── metrics/
│   └── plots/
│
├── verification_images/
├── classes.txt
├── requirements.txt
├── README.md
└── venv/

---

## Dataset Analysis

The first step was to understand the dataset:

- Counted number of images per class
- Identified class imbalance
- Verified folder structure and image integrity

This analysis helped guide later decisions such as:

- Using weighted loss
- Applying data augmentation
- Being careful with evaluation metrics

---

## Dataset Cleaning

The dataset contained quality issues common in real-world data.

To address this, CleanVision was used to automatically detect:

- Blurry images
- Low-quality images
- Aspect ratio anomalies
- Corrupted files

After cleaning:

- A separate cleaned dataset directory was created
- The original dataset was preserved
- Training and validation splits remained consistent

This step significantly improved data reliability.

---

## Data Preprocessing

Before training, images were preprocessed using:

- Image resizing
- Normalization using ImageNet mean and standard deviation
- Data augmentation:
  - Random horizontal flip
  - Random rotation
  - Color jitter
  - Random affine transformations

These steps helped improve generalization and robustness.

---

## Model Architecture

The model is based on ResNet50 using transfer learning.

### Why ResNet50?

- Proven performance on image classification tasks
- Residual connections improve training stability
- Works well with limited data
- Industry-accepted architecture

### Architecture Details

- Pretrained ResNet50 backbone
- Most layers frozen
- Last residual block fine-tuned
- Custom fully connected classification head
- Dropout added to reduce overfitting

---

## Training Strategy

Training was designed to be stable and reproducible.

### Key Settings

- Loss Function: CrossEntropyLoss with class weights and label smoothing
- Optimizer: Adam
- Learning rate scheduler
- Early stopping
- Best model checkpoint saving

Training was performed on CPU, as GPU was not required for this task.

---

## Model Evaluation

The model was evaluated on the validation set using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Learning curves
- Mean Average Precision (mAP)

### Results Summary

- Validation Accuracy: ~61%
- Weighted F1-score: ~0.65
- mAP (classification): ~0.76

Lower performance on some classes was expected due to:

- Strong class imbalance
- Very small sample size for certain classes
- Visual similarity between some vehicle types

---

## mAP Definition (Classification)

Although mAP is commonly used in object detection, it was computed here for multi-class classification by:

- Treating each class as one-vs-rest
- Computing Average Precision per class
- Averaging across all classes

This provides a threshold-independent evaluation metric.

---

## ONNX Export and Verification

After training:

- The best model checkpoint was exported to ONNX format
- ONNX Runtime was used for inference
- Predictions were verified on sample images
- Class mappings and confidence scores were validated

This confirms the model is deployment-ready.

---

## Classes File

The classes.txt file contains the class names in the exact order used by the model:

auto-rickshaw  
bicycle  
bus  
car  
e-rickshaw  
mini-bus  
mini-truck  
motorcycle  
rickshaw  
tractor  
truck  
van  

---

## How to Run the Project

### Install Dependencies

pip install -r requirements.txt

### Train the Model

python -m src.training.train

### Evaluate the Model

python -m src.training.evaluate

### Plot Training Curves

python scripts/plot_training_curves.py

### Export ONNX Model

python -m scripts.export_onnx

### Verify ONNX Model

python -m scripts.verify_model

---

## Final Notes

- This project demonstrates a complete ML lifecycle
- Focus was placed on clean code, explainability, and robustness
- The pipeline is modular and easy to extend
- Suitable for technical assessments and interviews

---

## Future Improvements

- Train for more epochs using GPU
- Try alternative architectures
- Improve class balance
- Use advanced augmentation
- Perform automated hyperparameter tuning

---

## Conclusion

This project successfully implements a professional, end-to-end vehicle image classification system.
It reflects real-world ML challenges and demonstrates practical solutions for each stage of the pipeline.
