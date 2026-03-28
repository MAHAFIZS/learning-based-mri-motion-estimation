# Learning-Based Motion Estimation for Dynamic MRI-like Sequences

## Overview
This project presents a learning-based approach to motion estimation in dynamic MRI-like image sequences. A convolutional neural network (CNN) is trained to predict motion maps from consecutive frames and is compared with classical optical-flow-based motion estimation.

The project demonstrates how data-driven models can complement traditional methods for analyzing motion in medical imaging.

---

## Motivation
Motion estimation is a fundamental problem in dynamic MRI, where physiological processes such as breathing or organ movement introduce temporal variability.

While classical approaches such as optical flow are widely used, learning-based methods offer the potential for more robust and adaptive motion estimation.

This project explores a simple but effective CNN-based approach to learning motion representations from image data.

---

## Key Contributions
- Developed a CNN-based pipeline for motion estimation from image sequences
- Generated synthetic MRI-like dynamic data with controlled motion
- Used optical flow to create motion-based supervision targets
- Trained and validated a neural network to predict motion maps
- Compared learning-based predictions with classical motion estimation

---

## Methodology

### Data Generation
Synthetic MRI-like frames are generated with:
- elliptical anatomical structures
- intensity variations
- controlled spatial motion
- realistic noise

### Motion Target
Dense optical flow (Farneback method) is used to compute motion magnitude maps, which serve as training targets.

### Model
A lightweight convolutional neural network:
- input: two consecutive frames  
- output: motion map  

### Training
- loss function: Mean Squared Error (MSE)
- optimizer: Adam
- training on synthetic motion sequences

### Evaluation
The model is evaluated by comparing predicted motion maps with optical-flow-derived targets and monitoring training/validation loss.

---

## Features
- Synthetic MRI-like data generation
- Optical-flow-based motion supervision
- CNN-based motion estimation
- Training and validation pipeline
- Visualization of predictions and targets
- Loss curve tracking

---

## Project Structure

learning-based-mri-motion-estimation/
├── output/
│ ├── training_curve.png
│ ├── prediction_examples.png
│ └── motion_cnn.pth
├── src/
│ └── train_motion_cnn.py
├── requirements.txt
└── README.md


---

## Installation
```bash
pip install -r requirements.txt

## Usage
python src/train_motion_cnn.py

Example Results

Training output:

Final validation loss: ~0.029
Stable convergence across epochs

Generated outputs:

Training loss curve
Predicted vs target motion maps
Saved trained model
Research Context

This project explores learning-based motion estimation in medical imaging and connects classical computer vision methods with data-driven approaches.

It is relevant to:

AI-assisted medical image analysis
motion estimation in dynamic MRI
hybrid pipelines combining physics-based and learning-based methods
Limitations
Uses synthetic MRI-like data instead of real MRI sequences
Supervision is derived from optical flow (not ground-truth motion fields)
Model is intentionally simple for demonstration purposes
Future Work
Training on real dynamic MRI datasets
Learning direct motion fields instead of magnitude only
Integration with reconstruction pipelines
Real-time motion estimation for adaptive MRI
Comparison with advanced deep learning models
Author

M A Hafiz
Medical Engineering | MRI & Biomedical Imaging
