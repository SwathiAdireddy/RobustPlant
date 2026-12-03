# RobustPlant

**Investigating Generalization and Robustness in Deep Learning Models for Plant Disease Classification Across Different Data Distributions**

RobustPlant investigates whether high plant-disease classification performance on a curated dataset transfers to images from a different dataset.

## Research Question

How does model performance change when a plant disease classifier trained and tested on PlantVillage is evaluated on an external subset of PlantDoc?

## Overview

- **Source / in-distribution dataset:** PlantVillage color images
- **External evaluation dataset:** Selected PlantDoc test folders
- **Classes:** 38 PlantVillage output classes; 14 matched PlantDoc evaluation classes
- **Models:** Custom CNN and ImageNet-pretrained ResNet18
- **Framework:** PyTorch
- **Evaluation metrics:** Accuracy, macro F1, weighted F1, and class-wise classification report

## Datasets

### 1. PlantVillage

- 54,305 color images
- 38 classes
- Stratified split: 70% training, 15% validation, 15% testing
- Held-out test set: 8,146 images

Only the `raw/color` images were used. Grayscale and segmented variants were excluded.

### 2. PlantDoc

- Test directory inspected: 236 images in 27 folders
- Corrupted images detected: 0
- External evaluation subset: 115 images from 14 candidate matched folders
- PlantDoc was not used for training, fine-tuning, or model selection.

The selected folder-to-class mappings are based on folder names and visual inspection. They should be treated as candidate mappings rather than individually verified diagnoses.

## Methodology

### Preprocessing

- Resize images to 224 × 224 pixels.
- Convert images to tensors.
- Normalize using ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
- Training augmentation: random horizontal flip and random rotation up to 15 degrees.

### Custom CNN

A custom convolutional neural network consisting of:

- Four convolutional stages with 32, 64, 128, and 256 channels.
- Batch normalization.
- ReLU activation.
- Max pooling.
- Adaptive average pooling.
- Dropout-based classification head.

Training configuration:
- Epochs: 5
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Cross-entropy loss

### ResNet18

ImageNet-pretrained ResNet18 with a replaced 38-class final classification layer.

The pretrained backbone was frozen, and only the final classification layer was trained for five epochs.

Training configuration:
- Epochs: 5
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Cross-entropy loss
- Transfer learning approach: Frozen-backbone feature extraction.

This is frozen-backbone transfer learning, not full-network fine-tuning.

## Experimental Results

### 1. PlantVillage Test Performance

| Model | Accuracy | Macro F1 | Weighted F1 | Best Validation Accuracy |
|---|---:|---:|---:|---:|
| Custom CNN | 89.15% | 0.8558 | 0.8870 | 88.49% |
| ResNet18 | 94.76% | 0.9297 | 0.9477 | 95.16% |

ResNet18 achieved higher test accuracy and F1-scores than the custom CNN in this experiment.

### 2. ResNet18 External Evaluation

| Dataset | Images | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| PlantVillage Test | 8,146 | 94.76% | 0.9297 | 0.9477 |
| Selected PlantDoc Subset | 115 | 23.48% | 0.2334 | 0.2328 |

The accuracy difference between the PlantVillage test split and the selected PlantDoc subset is **71.28 percentage points**.

The model predicted 37 of 115 PlantDoc images (32.17%) as classes outside the 14 selected evaluation classes.

The model still produces one of its 38 PlantVillage class predictions for every image; it has no explicit unknown-class rejection mechanism.

## Key Interpretation

The results indicate a substantial generalization gap between the PlantVillage test split and this selected PlantDoc subset.

They do not establish a single cause for the gap. Differences in image conditions, dataset composition, label ambiguity, class coverage, and small per-class sample sizes may all affect the result.

The findings highlight the importance of evaluating deep learning models on external datasets rather than relying exclusively on in-distribution test performance.

## Limitations

- External evaluation includes only 115 images and 14 selected folders.
- Some classes have very small support (4–11 images).
- Folder names and visual inspection do not guarantee perfectly verified labels.
- The 38-class model was scored on a 14-class subset; predictions outside that subset were counted as incorrect.
- The PlantVillage split was random and stratified at image level; duplicate or near-duplicate grouping was not performed.
- Only one random split and one training run per model were reported.
- ResNet18's pretrained backbone remained frozen; full fine-tuning was not evaluated.
- No confidence intervals, calibration, or uncertainty estimation were performed.

## Repository Structure

The repository is organized as follows:

```text
RobustPlant/
│
├── models/
│   └── model_information.md
│
├── notebooks/
│   └── RobustPlant_01_Research_Setup.ipynb
│
├── results/
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── plantdoc_prediction_distribution.csv
│   ├── resnet18_generalization_comparison.csv
│   └── resnet18_generalization_comparison.png
│
├── .gitignore
├── README.md
└── requirements.txt
```

Large datasets and trained model checkpoints are not included in this repository.

The trained checkpoints are retained separately.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab

## Reproducibility

Experiments were conducted using Google Colab with an NVIDIA Tesla T4 GPU.

### Experimental Environment

| Component | Version |
|---|---|
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| CUDA | 13.0 |
| GPU | NVIDIA Tesla T4 |
| NumPy | 2.4.6 |
| Pandas | 2.2.3 |
| Matplotlib | 3.10.0 |
| Scikit-learn | 1.6.1 |

The training experiments used GPU acceleration.

The notebook and experimental results are included in this repository for reference.

The `requirements.txt` file lists the project dependencies. For GPU execution, install a compatible CUDA-enabled PyTorch and Torchvision build.

For reproducibility, refer to the research notebook for dataset preparation, preprocessing, model architecture, training configuration, and evaluation procedures.

## Future Work

1. Verify PlantDoc labels and increase the external evaluation sample.
2. Inspect class-wise errors and confusion patterns.
3. Compare stronger augmentation strategies.
4. Fine-tune selected ResNet18 layers and compare against the frozen-backbone baseline.
5. Evaluate additional architectures.
6. Add Grad-CAM visual explanations.
7. Investigate confidence calibration, unknown-class detection, and domain-generalization methods.
8. Repeat experiments with multiple random seeds and report uncertainty.

## Dataset Sources and Attribution

This project uses publicly available datasets for research and educational purposes.

### PlantVillage

- Dataset repository: https://github.com/spMohanty/PlantVillage-Dataset
- Research paper: *Using Deep Learning for Image-Based Plant Disease Detection*
- Authors: Sharada P. Mohanty, David P. Hughes, and Marcel Salathé.
- Publication: Frontiers in Plant Science, 2016.
- DOI: 10.3389/fpls.2016.01419

### PlantDoc

- Dataset repository: https://github.com/pratikkayal/PlantDoc-Dataset
- Research paper: *PlantDoc: A Dataset for Visual Plant Disease Detection*
- Authors: Davinder Singh et al.
- Publication: CoDS-COMAD, 2020.
- DOI: 10.1145/3371158.3371196

### Attribution Notice

The original datasets, images, and annotations belong to their respective authors and contributors.

This repository contains independent experimental code, evaluation results, and research documentation. It does not claim ownership of the original datasets.

Please consult the original dataset repositories and applicable licenses before redistributing dataset materials or using them commercially.
