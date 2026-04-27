# IC Fault Detection System for Semiconductor Quality Control

A Computer Vision-based fault detection system for semiconductor quality control utilizing Convolutional Neural Networks (CNNs) and TensorFlow. This project implements real-time identification of diverse IC defects such as microcracks, misalignments, and electrical failures, achieving 91.9% accuracy through transfer learning.

## Research Overview

The sphere of semiconductor manufacturing requires extreme precision; even the slightest defect can result in significant losses. Conventional inspection methods often fail to detect complex, minor defects like microcracks. This project implements the methodology proposed in the research paper to automate real-time fault detection.

## Core Features

- Diverse Defect Detection: Identifies microcracks, misalignments, contamination, and damaged components.
- Real-Time Processing: Integrated with production lines via high-performance computing (GPUs) for low-latency feedback.
- Transfer Learning: Utilizes pre-trained architectures (ResNet50/VGG16) to optimize performance on industrial datasets.

## Performance Benchmarks

The proposed CNN model outstrips conventional architectures in accuracy and reliability.

| Model | Accuracy (%) | Precision (%) | F1-Score (%) | AUC (%) |
| --- | ---: | ---: | ---: | ---: |
| Proposed CNN | 91.9 | 91.9 | 97.5 | 98.1 |
| ResNet50 | 87.1 | 87.8 | 97.4 | 96.5 |
| VGG16 | 81.5 | 97.4 | 91.5 | 95.3 |
| AlexNet | 67.0 | 67.8 | 87.4 | 88.1 |

Data derived from research results.

## Methodology

The system follows a systematic four-stage pipeline:

1. Image Acquisition: High-resolution imaging of wafers and IC components using digital microscopes.
2. Preprocessing: Includes scaling (224x224), grayscale normalization, contrast enhancement, and data augmentation (random rotations, flipping, color jittering).
3. Architecture: A multi-layered CNN featuring convolutional layers for feature extraction, pooling layers for downsampling, and fully connected layers for classification.
4. Training: Optimized using the Adam optimizer and Sparse Categorical Cross-entropy loss function.

## Evaluation

Evaluation is conducted through:

- Confusion Matrices: To visualize true/false positives for specific defect classes.
- ROC/AUC Analysis: To measure the model's ability to distinguish between defective and healthy circuits.
- Sensitivity and Specificity: The proposed model achieves 92% sensitivity and 95.6% specificity.

## Tech Stack

- Language: Python
- Framework: TensorFlow
- Libraries: NumPy, Matplotlib, Scikit-learn, Seaborn
- Hardware Requirement: GPU-enabled high-performance computing for real-time inference

## Result Screenshots

- Training Output: [results/training-result.png](results/training-result.png)
- Evaluation Output: [results/evaluation-result.png](results/evaluation-result.png)