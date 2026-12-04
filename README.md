
# Healthcare Synthetic Data Generation

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-Generative%20Models-blue)
![Healthcare](https://img.shields.io/badge/Domain-Healthcare-green)

## Project Overview

This research project investigates deep learning-based synthetic data generation across four healthcare data modalities:

- Electrocardiogram (ECG)
- Computed Tomography (CT)
- Chest X-ray
- Magnetic Resonance Imaging (MRI)

The study explores generative models, latent space modeling, training optimization, data leakage detection, and synthetic data quality assessment.

Baseline models are evaluated and enhanced through different training strategies and sampling techniques to improve distribution similarity, generation quality, and diversity while investigating potential memorization risks.

## Research Objectives

- Generate synthetic healthcare signals and medical images.
- Investigate the limitations of baseline generative models.
- Improve generation quality through advanced training and sampling strategies.
- Compare real and synthetic data using quantitative and qualitative metrics.
- Investigate data leakage, duplicate samples, and potential model memorization.
- Analyze the trade-off between generation quality and diversity.

## Datasets

| Modality | Dataset | Selected Data |
|---|---|---|
| ECG | MIT-BIH Arrhythmia Database | Normal heartbeats |
| CT | OrganAMNIST | Liver |
| X-ray | PneumoniaMNIST | Pneumonia |
| MRI | Brain Tumor MRI Dataset | No Tumor |

## Methodology

### 1. ECG Synthetic Data Generation

- One-dimensional Variational Autoencoder (1D VAE)
- Beta-Variational Autoencoder (Beta-VAE)
- Gaussian Mixture Model (GMM)
- Signal filtering and normalization
- R-peak-centered heartbeat segmentation
- Latent space modeling
- Power Spectral Density (PSD) analysis
- Dynamic Time Warping (DTW) analysis

GMM-based latent sampling improved signal amplitude and frequency distribution similarity compared with standard normal sampling.

### 2. CT Synthetic Data Generation

Three generative approaches were investigated:

- Baseline DCGAN
- Improved DCGAN with Exponential Moving Average (EMA)
- Wasserstein GAN with Gradient Penalty (WGAN-GP)

The improved DCGAN incorporates asymmetric learning rates, one-sided label smoothing, EMA, and extended training.

Although WGAN-GP was explored as an alternative, DCGAN + EMA achieved better FID and KID scores in the conducted experiments.

### 3. X-ray Synthetic Data Generation

- Baseline DCGAN
- Duplicate detection using image hashing
- Dataset cleaning
- Exponential Moving Average (EMA)
- Extended training
- Validation-based model selection

The improved model achieved substantial reductions in FID and KID scores.

### 4. MRI Synthetic Data Generation

- Convolutional Beta-VAE
- Gaussian Mixture Model sampling
- Data leakage and duplicate analysis
- Dataset cleaning and model retraining
- GMM-Mu and GMM-Z sampling
- AIC/BIC-based component selection
- Latent variance regularization
- Structural similarity analysis

Variance regularization was introduced to reduce highly similar synthetic samples while maintaining generation quality.

## Evaluation Metrics

| Category | Metrics |
|---|---|
| Reconstruction | MSE, RMSE, MAE, SSIM, PSNR |
| Signal Similarity | PSD Error, DTW |
| Image Generation Quality | FID, KID |
| Distribution Similarity | Wasserstein Distance, Jensen-Shannon Distance |
| Image Statistics | Mean, Standard Deviation, Contrast, Entropy |
| Diversity | Pairwise Euclidean Distance, Diversity Ratio, Pairwise SSIM |
| Memorization Analysis | Pixel and Feature Nearest Neighbors, Maximum SSIM, Hash-Based Duplicate Detection |

## Experimental Results

### ECG Results

| Metric | Beta-VAE | Beta-VAE + GMM | Reduction |
|---|---:|---:|---:|
| PSD Error | 0.011130 | 0.001960 | 82.39% |
| DTW | 12.757929 | 4.752447 | 62.75% |

### CT Results

Evaluation using 1,000 samples per group.

| Model | FID | KID |
|---|---:|---:|
| Baseline DCGAN | 182.2012 | 0.197239 |
| DCGAN + EMA | 162.1855 | 0.170365 |
| WGAN-GP | 247.0957 | 0.303442 |

The improved DCGAN reduced FID by 10.99% and KID by 13.63%. However, improvements were not consistent across all pixel-level and diversity metrics.

### X-ray Results

| Model | Samples | FID | KID |
|---|---:|---:|---:|
| Baseline DCGAN | 390 | 183.141388 | 0.205179 |
| DCGAN + EMA | 390 | 56.708126 | 0.026635 |
| DCGAN + EMA (Clean Test) | 387 | 56.641308 | 0.027132 |

For the matched sample count of 390:

- FID reduction: 69.04%
- KID reduction: 87.02%

The clean-test results are reported separately because of the different sample count.

### MRI Results

Results from models retrained using the cleaned training dataset, with 400 samples per method.

| Method | FID | KID |
|---|---:|---:|
| Beta-VAE | 229.8486 | 0.249328 |
| GMM-Mu | 164.1924 | 0.139991 |
| GMM-Z | 203.6678 | 0.215781 |
| Original Controlled GMM-Mu | 170.0390 | 0.152651 |
| Regularized GMM-Mu | 170.3110 | 0.152997 |

Regularized GMM-Mu achieved a balance between generation quality and reduced sample repetition.

### MRI Variance Regularization

| Metric | Before | After |
|---|---:|---:|
| Minimum Pairwise Distance | 0.104188 | 1.302387 |
| Pairs with SSIM >= 0.95 | 9 | 3 |
| Pairs with SSIM >= 0.99 | 4 | 0 |
| Test FID | 170.0390 | 170.3110 |

The regularization strategy reduced highly similar synthetic image pairs with only a 0.16% increase in FID in the controlled comparison.

## Key Findings

| Modality | Selected Approach | Main Finding |
|---|---|---|
| ECG | Beta-VAE + GMM | 82.39% reduction in PSD error |
| CT | DCGAN + EMA | 10.99% reduction in FID |
| X-ray | DCGAN + EMA | 69.04% reduction in FID |
| MRI | Regularized GMM-Mu | Elimination of pairs with SSIM >= 0.99 in the controlled experiment |

These findings highlight the importance of modality-specific model selection, data quality, latent space modeling, and multi-metric evaluation.

## Technologies

- Python
- PyTorch
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Google Colab

## Limitations

- Synthetic medical images and signals have not been clinically validated.
- Similarity and nearest-neighbor analyses do not constitute formal privacy guarantees.
- Patient-level independence has not been verified for the MRI dataset.
- FID and KID are sensitive to evaluation settings and sample sizes.
- Experiments using different dataset splits are not directly comparable.
- Downstream clinical utility requires further investigation.

## Future Work

- Diffusion-based synthetic medical data generation
- Conditional generative models
- Higher-resolution medical image generation
- Patient-level dataset separation
- Formal privacy and memorization evaluation
- Downstream classification and detection experiments
- Clinical validation with domain experts

## Research Context

This project was conducted as part of graduate-level research in Computer Engineering, focusing on artificial intelligence, deep learning, and synthetic healthcare data generation.

## Disclaimer

This project is intended for academic and research purposes only. Generated samples are not intended for clinical diagnosis, treatment, or medical decision-making.
