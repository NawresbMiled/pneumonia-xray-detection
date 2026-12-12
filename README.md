# Pneumonia Detection from Chest X-Rays

A convolutional neural network (TensorFlow/Keras) that classifies chest X-rays as Normal or Pneumonia. Course project, not a medical tool.

## Data
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) from Kaggle: 5,856 images.

## Method
- Images resized to 150x150 and rescaled
- Augmentation: rotation, zoom, horizontal flip
- Two convolutional layers, one dense layer, dropout
- Feature map visualization

## Results on the test set (624 images)
| Class | Precision | Recall | F1 |
|---|---|---|---|
| Normal | 0.94 | 0.70 | 0.80 |
| Pneumonia | 0.84 | 0.97 | 0.90 |

Accuracy: 87%

## Limitations and next steps
- The validation set has only 16 images
- 30% of normal X-rays were classified as pneumonia
- Next: class weights, a larger validation set and Grad-CAM

## Tools
Python, TensorFlow/Keras, scikit-learn, Matplotlib, Seaborn
