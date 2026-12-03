# RobustPlant

**Investigating Generalization and Robustness in Deep Learning Models for Plant Disease Classification Across Different Data Distributions**

RobustPlant investigates whether high plant-disease classification performance on a curated dataset transfers to images from a different dataset.

## Research question

How does model performance change when a plant disease classifier trained and tested on PlantVillage is evaluated on an external subset of PlantDoc?

## Overview

- **Source / in-distribution dataset:** PlantVillage color images
- **External evaluation dataset:** selected PlantDoc test folders
- **Classes:** 38 PlantVillage output classes; 14 matched PlantDoc evaluation classes
- **Models:** custom CNN and ImageNet-pretrained ResNet18
- **Framework:** PyTorch
- **Evaluation:** accuracy, macro F1, weighted F1, class-wise classification report

## Datasets

### PlantVillage

- 54,305 color images
- 38 classes
- Stratified split: 70% train, 15% validation, 15% test
- Held-out test set: 8,146 images

Only the `raw/color` images were used. Grayscale and segmented variants were excluded.

### PlantDoc

- Test directory inspected: 236 images in 27 folders
- Corrupted images detected: 0
- External evaluation subset: 115 images from 14 candidate matched folders
- PlantDoc was not used for training, fine-tuning, or model selection.

The selected folder-to-class mappings are based on folder names and visual inspection. They should be treated as candidate mappings rather than individually verified diagnoses.

## Method

### Preprocessing

- Resize to 224 × 224
- Convert to tensor
- Normalize with ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`
- Training augmentation: random horizontal flip and random rotation up to 15 degrees

### Custom CNN

Four convolutional stages (32, 64, 128, 256 channels), batch normalization, ReLU, max pooling, adaptive average pooling, and a dropout-based classifier. Trained for five epochs with Adam (learning rate 0.001) and cross-entropy loss.

### ResNet18

ImageNet-pretrained ResNet18 with a replaced 38-class final layer. The pretrained backbone was frozen; only the final classification layer was trained for five epochs using Adam (learning rate 0.001) and cross-entropy loss. This is frozen-backbone transfer learning, not full-network fine-tuning.

## Results

### PlantVillage test performance

| Model | Accuracy | Macro F1 | Weighted F1 | Best validation accuracy |
|---|---:|---:|---:|---:|
| Custom CNN | 89.15% | 0.8558 | 0.8870 | 88.49% |
| ResNet18 | 94.76% | 0.9297 | 0.9477 | 95.16% |

### ResNet18 external evaluation

| Dataset | Images | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| PlantVillage test | 8,146 | 94.76% | 0.9297 | 0.9477 |
| Selected PlantDoc subset | 115 | 23.48% | 0.2334 | 0.2328 |

The accuracy difference between the PlantVillage test split and the selected PlantDoc subset is **71.28 percentage points**.

The model predicted 37 of 115 PlantDoc images (32.17%) as classes outside the 14 selected evaluation classes. The model still produces one of its 38 PlantVillage class predictions for every image; it has no explicit unknown-class rejection mechanism.

## Key interpretation

The results indicate a substantial generalization gap between the PlantVillage test split and this selected PlantDoc subset. They do not establish a single cause for the gap. Differences in image conditions, dataset composition, label ambiguity, class coverage, and small per-class sample sizes may all affect the result.

## Limitations

- External evaluation includes only 115 images and 14 selected folders.
- Some classes have very small support (4–11 images).
- Folder names and visual inspection do not guarantee perfectly verified labels.
- The 38-class model was scored on a 14-class subset; predictions outside that subset were counted as incorrect.
- The PlantVillage split was random and stratified at image level; duplicate or near-duplicate grouping was not performed.
- Only one random split and one training run per model were reported.
- ResNet18's pretrained backbone remained frozen; full fine-tuning was not evaluated.
- No confidence intervals, calibration, or uncertainty estimation were performed.

## Project structure

A suggested repository structure:

```text
RobustPlant/
├── models/
│   ├── model_information.md
├── notebooks/
│   └── RobustPlant_01_Research_Setup.ipynb
├── results/
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── resnet18_generalization_comparison.csv
│   ├── resnet18_generalization_comparison.png
│   └── plantdoc_prediction_distribution.csv
├── .gitignore
├── README.md
└── requirements.txt
```

Do not commit large datasets or model checkpoints without checking repository size limits and dataset licenses. Add the actual dataset source URLs, license details, notebook, and final artifact paths before publishing.

## Future work

1. Verify PlantDoc labels and increase the external evaluation sample.
2. Inspect class-wise errors and confusion patterns.
3. Compare stronger augmentation strategies.
4. Fine-tune selected ResNet18 layers and compare against the frozen-backbone baseline.
5. Evaluate additional architectures.
6. Add Grad-CAM visual explanations.
7. Investigate confidence calibration, unknown-class detection, and domain-generalization methods.
8. Repeat experiments with multiple random seeds and report uncertainty.

## Reproducibility

Experiments were conducted using Google Colab with an NVIDIA Tesla T4 GPU.

### Experimental Environment

- Python: Google Colab environment
- Framework: PyTorch 2.14.1
- Torchvision: 0.29.1
- CUDA: 13.0
- GPU: NVIDIA Tesla T4
- NumPy: 2.4.6
- Pandas: 2.2.3
- Matplotlib: 3.10.0
- Scikit-learn: 1.6.1

The training experiments used GPU acceleration. The notebook and experimental results are included in this repository for reference.

For reproducibility, refer to the research notebook for dataset preparation, preprocessing, model architecture, training configuration, and evaluation procedures.

## Citation and attribution

Please cite and follow the usage terms of the original PlantVillage and PlantDoc dataset sources when redistributing or publishing results. This repository describes experiments performed on those datasets; it does not claim ownership of the datasets.
