# Model Information

This directory documents the deep learning models developed for the RobustPlant research project.

## 1. Custom CNN

- Architecture: Four convolutional blocks with Batch Normalization and ReLU activation.
- Channels: 32, 64, 128, and 256.
- Classifier: Fully connected layers with Dropout.
- Optimizer: Adam.
- Learning rate: 0.001.
- Training epochs: 5.
- Best validation accuracy: 88.49%.
- Test accuracy: 89.15%.
- Test macro F1-score: 0.8558.
- Test weighted F1-score: 0.8870.

## 2. ResNet18

- Architecture: ResNet18 pretrained on ImageNet.
- Transfer learning approach: Frozen backbone with a newly trained classification head.
- Training epochs: 5.
- Best validation accuracy: 95.16%.
- Test accuracy: 94.76%.
- Test macro F1-score: 0.9297.
- Test weighted F1-score: 0.9477.

## Checkpoints

The trained model checkpoints were saved during experimentation:

- `best_custom_cnn.pth`
- `best_resnet18.pth`

The checkpoint files are retained separately and are not included in this GitHub repository.

## Note

The reported results correspond to the experimental setup described in the research notebook. The models were trained and evaluated on the PlantVillage dataset, with additional external evaluation using a selected PlantDoc subset.
