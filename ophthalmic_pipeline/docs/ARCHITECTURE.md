# Autonomous Ophthalmology Deep Learning Pipeline: Architecture & Engineering Specification

## 1. Executive Summary
The Autonomous Ophthalmology Deep Learning Pipeline is a production-grade clinical AI platform designed for automated diagnostic screening and biomarker quantification across multimodal retinal and anterior segment ocular imaging.

The architecture synthesizes:
- **11 Clinical Cohort Benchmarks**: EDDFS_dataset, EyePACS, APTOS 2019, ODIR, REFUGE, RIGA, DRIONS-DB, IDRiD, Messidor-1, Messidor-2, and DDR.
- **Foundation Vision Backbones**: RETFound (Ophthalmic ViT MAE), DINOv3, MONAI DenseNet121, EfficientNetV2-S, and ConvNeXtV2.
- **Zero-Shot & Promptable Segmentation**: SAM2 (Segment Anything in Medical Images adapter), U-Net, and Attention U-Net.
- **Bayesian Uncertainty Quantification**: Monte-Carlo Dropout (MC-Dropout), Deep Ensembles, and Temperature Scaling Calibration.
- **High-Throughput Acceleration**: Dynamic ONNX and NVIDIA TensorRT FP16 serialization.

---

## 2. Unified Dataset Architecture

The platform enforces a standardized hierarchical storage taxonomy ensuring strict separation of anatomical pathologies and multi-annotator segmentation targets:

```
datasets/
├── glaucoma/                   # Glaucomatous optic neuropathy fundus scans
├── diabetic_retinopathy/       # ICDR grades 0-4 (No DR, Mild, Moderate, Severe, PDR)
├── cataract/                   # Slit-lamp biomicroscopy & LOCS III opacities
├── amd/                        # Early/Intermediate dry AMD & neovascular wet AMD
├── normal/                     # Physiologically healthy control eyes
├── segmentation/               # Pixel-level binary & multi-channel segmentation
│   ├── optic_disc/            # Neuroretinal disc boundaries (dx, dy, dw, dh)
│   ├── optic_cup/             # Optic nerve physiological cup boundaries
│   ├── vessels/               # Microvascular arterial and venous trees
│   └── lesions/               # Microaneurysms, hemorrhages, hard/soft exudates
└── metadata/                   # High-throughput columnar metadata
    ├── metadata.parquet       # Unified catalog indexed by SHA-256 & dHash
    ├── train.parquet          # Stratified 70% patient-level training partition
    ├── val.parquet            # Stratified 15% validation partition
    └── test.parquet           # Stratified 15% out-of-sample test partition
```

### 2.1 Deduplication & Integrity Protocol
Every candidate scan undergoes dual-stage deduplication:
1. **Cryptographic Integrity**: SHA-256 byte-level hash checking against registry collision databases.
2. **Perceptual Fingerprinting**: 64-bit difference hash (`dHash`) with Hamming distance threshold $\tau \le 4$, discarding duplicate crops or alternate compression artifacts.

---

## 3. Retinal Preprocessing Engine

Raw fundus photographs exhibit wide inter-device variance in optical illumination, vignetting, and field-of-view geometry. The preprocessing engine standardizes each image through a 5-stage mathematical pipeline:

1. **Circular Field-of-View (FOV) Extraction**:
   - Luminance thresholding creates an initial binary mask of the active ocular aperture.
   - Morphological opening and closing eliminate perimeter eyelashes and eyelid shadows.
   - The detected fundus disk is centered and padded to an exact $512 \times 512$ square array.

2. **Graham Illumination Normalization**:
   - Compensates for non-uniform fundus camera illumination by subtracting a heavily Gaussian-blurred local mean:
     $$I_{\text{norm}}(x, y) = 4 \cdot I(x, y) - 4 \cdot \text{GaussianFilter}(I(x, y); \sigma = 30) + 128$$

3. **Contrast Limited Adaptive Histogram Equalization (CLAHE)**:
   - Converted to CIELAB color space.
   - Adaptive histogram equalization applied strictly to luminance channel ($L^*$) with clip limit $2.5$ and $8 \times 8$ contextual tiles to preserve natural chromaticity.

4. **Green Channel Photometry**:
   - The green spectral channel ($\sim 540\text{ nm}$) exhibits maximum optical absorption by intravascular hemoglobin, providing optimal contrast for microaneurysms and vessel arcades.

---

## 4. Model Architectures & Deep Learning Backbones

### 4.1 Classification Foundation Models
- **RETFound / DINOv3**: Vision Transformer (ViT-Base/16) pre-trained on millions of unlabeled retinal images using Masked Autoencoding (MAE). Captures long-range topological relationships between peripapillary and macular regions.
- **MONAI DenseNet121**: Densely connected convolutional network from Project MONAI featuring iterative feature reuse, tailored for medical radiologic and ophthalmic pattern detection.
- **EfficientNetV2**: Compound-scaled neural architecture with progressive learning and Fused-MBConv blocks for minimal inference latency.
- **ConvNeXtV2**: Modernized pure convolutional backbone utilizing 7x7 depthwise convolutions and Global Response Normalization (GRN).

### 4.2 Segmentation Networks
- **SAM2 Retinal Adapter**: Foundation promptable mask segmentation using high-resolution image encoders and memory-attention modules.
- **Attention U-Net**: Incorporates additive attention gates at skip connections, filtering out irrelevant retinal background and focusing feature maps onto the optic nerve head and microvascular bifurcations.

---

## 5. Bayesian Uncertainty & Calibration Mathematics

To prevent clinically hazardous overconfidence, the pipeline integrates three orthogonal uncertainty estimation mechanisms:

1. **Monte-Carlo Dropout (MC-Dropout)**:
   - With dropout active ($p = 0.3$), $T = 20$ stochastic forward passes are evaluated:
     $$\mu_c = \frac{1}{T}\sum_{t=1}^T p_c^{(t)}, \quad \sigma_c^2 = \frac{1}{T}\sum_{t=1}^T \left(p_c^{(t)} - \mu_c\right)^2$$
   - 95% Confidence Intervals are computed as $[\mu_c - 1.96\sigma_c, \mu_c + 1.96\sigma_c]$.

2. **Temperature Scaling Calibration**:
   - Post-hoc logit scaling using learned temperature parameter $T > 0$:
     $$p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$
   - Fitted on validation logits using negative log-likelihood (NLL) optimization.

3. **Expected Calibration Error (ECE)**:
   $$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left|\text{acc}(B_m) - \text{conf}(B_m)\right|$$
