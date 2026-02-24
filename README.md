# Wafer Defect Classification (PyTorch CNN)

## Overview

This project trains a convolutional neural network (CNN) to classify semiconductor wafer images as **defect** or **no defect**.

The focus was on building a clean and reproducible training pipeline using PyTorch, including preprocessing, validation, checkpointing, and model interpretability using Grad-CAM.

---

## Dataset Source

The wafer image data used in this project was sourced from the **NEU Surface Defect Database** on Kaggle:

https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database

Due to dataset size limitations, the full dataset is not included in this repository. Users must download the dataset from Kaggle and organize it into the expected folder structure before running the training notebook.

---

## Dataset Structure

The dataset follows the standard `ImageFolder` layout:

```
binary_dataset/
  train/
    defect/
    no_defect/
  validation/
    defect/
    no_defect/
```

Images are resized to 128x128 and normalized before being passed into the network.

The pipeline supports both grayscale and RGB inputs.

---

## Preprocessing Pipeline

- Optional grayscale conversion  
- Resize to 128×128  
- Tensor conversion  
- Normalization (mean=0.5, std=0.5)  
- Batch loading using `DataLoader`  

Training and validation datasets are handled separately to prevent data leakage.

---

## Model Architecture

Custom CNN built in PyTorch:

- 4 convolutional blocks:
  - Conv2D  
  - BatchNorm  
  - ReLU  
  - MaxPooling  
- Fully connected classifier  
- Dropout for regularization  
- CrossEntropyLoss  
- Adam optimizer (learning rate = 1e-3)  

The model automatically saves the best weights based on validation accuracy.

---

## Training Details

- GPU support via `torch.device`
- Separate training and validation loops
- Accuracy and loss tracked per epoch
- Best model saved to:

```
models/baseline_cnn.pth
```

---

## Results

Validation set size: **460 images**

Performance:

- Accuracy: **98.04%**
- Macro F1 Score: **0.972**
- Weighted F1 Score: **0.981**

The model converges quickly and generalizes well on the validation set.

---

## Model Interpretability (Grad-CAM)

To verify the model was focusing on relevant defect regions, Grad-CAM was implemented on the final convolution layer.

For random validation samples, heatmaps are generated and overlaid on the original wafer image. This helps confirm the model is attending to defect-related areas rather than background noise.

Grad-CAM outputs are saved to:

```
results/gradcam/
```

---

## Tech Stack

- Python  
- PyTorch  
- torchvision  
- NumPy  
- OpenCV  
- Matplotlib  

---

## Project Structure

```
binary_dataset/
notebooks/
models/
results/
src/
README.md
requirements.txt
```

---

## How to Run

1. Install dependencies:

```
pip install -r requirements.txt
```

2. Open and run:

```
notebooks/02_train_wafer_classifier.ipynb
```

---

## Future Improvements

- Expand dataset size  
- Experiment with deeper CNN architectures  
- Add data augmentation  
- Explore anomaly detection for unseen defect types  
- Optimize inference speed for deployment scenarios  