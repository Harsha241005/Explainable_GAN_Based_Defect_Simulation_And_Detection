# Explainable GAN-Based Defect Simulation and Detection for Industrial Manufacturing

This project implements an end-to-end pipeline for **industrial defect detection** using a combination of:
- Generative Adversarial Networks (GANs) for **synthetic defect creation**
- Convolutional Neural Networks (CNNs) for **defect classification**
- Explainable AI (XAI) techniques such as **Grad-CAM** and **SHAP**

The primary goal is to solve the **data imbalance problem** found in industrial manufacturing, where defective samples are rare.  
This pipeline uses the **MVTec Anomaly Detection dataset** and provides a scalable, explainable, and reproducible workflow.

---

## Google Drive (Data + Outputs)

**Download full data/ and outputs/ folders:**  
https://drive.google.com/drive/folders/1A4RG0wWAZWgDJxG18n4H3hC6XFjGD1Iu?usp=drive_link

After downloading, place them in:

```
data/
outputs/
```

---

## Key Features

- **GAN-based defect simulation** to expand defective data  
- **Patch extraction & blending** pipeline for realistic synthetic defects  
- **CNN classifier (ResNet18)**:
  - Baseline model  
  - Retrained with GAN-generated samples  
- **Explainability modules**:
  - Grad-CAM heatmaps  
  - SHAP superpixel explanations  
- Supports **bottle**, **pill**, **tile**, and **wood** categories  
- All GAN & CNN trained weights included via **Git LFS**

---

## Project Structure

```
Explainable_GAN_Based_Defect_Simulation_And_Detection/
│
├── models/                   
│   ├── bottle/                         
│   ├── pill/
│   ├── tile/
│   └── wood/
│
├── notebooks/
│   ├── env_setup.ipynb
│   ├── bottle/
│   ├── pill/
│   ├── tile/
│   └── wood/
│
├── outputs/        # synthetic images (ignored in Git)
├── data/           # datasets, patches (ignored in Git)
│
└── README.md
```

---

## Dataset Setup (MVTec AD)

Download MVTec AD from:  
https://www.mvtec.com/company/research/datasets/mvtec-ad

Place it inside:

```
data/mvtec/
```

---

## Pipeline Overview

### Data Preparation  
`notebooks/<category>/data_prep.ipynb`

### GAN Training  
`notebooks/<category>/gan_train.ipynb`

### Synthetic Defect Generation  
`notebooks/<category>/blending_syn_img.ipynb`

### Baseline CNN Training  
`notebooks/<category>/baseline_cnn.ipynb`

### Retrained CNN with GAN Data  
`notebooks/<category>/retrained_cnn.ipynb`

### Explainability  
`notebooks/<category>/grad_cam.ipynb`  
`notebooks/<category>/shap.ipynb`

---

## Result Summary 

| Category | Baseline Acc | Retrained Acc | Improvement |
|---------|--------------|----------------|-------------|
| Bottle  | 0.8% | 0.99% | +0.19% |
| Pill    | 0.875% | 0.952% | +0.077% |
| Tile    | 0.83% | 0.9% | +0.07% |
| Wood    | 0.68% | 0.74% | +0.06% |

---

## Models & Weights

All model weights are stored in:

```
models/<category>/
```

Managed via **Git LFS**.

---

## Installation

### Clone the repo:

```
git clone https://github.com/Harsha241005/Explainable_GAN_Based_Defect_Simulation_And_Detection
cd Explainable_GAN_Based_Defect_Simulation_And_Detection
```

### Install dependencies:

```
pip install -r requirements.txt
```

---

## Contributing

1. Fork the repo  
2. Create a branch  
3. Submit a PR  

---

## Citation

```
@misc{harsha2025defectgan,
  title = {Explainable GAN-Based Defect Simulation and Detection for Industrial Manufacturing},
  author = {Harsha Vallabhasetti},
  year = {2025},
  howpublished = {\url{https://github.com/Harsha241005/Explainable_GAN_Based_Defect_Simulation_And_Detection}}
}
```

---
