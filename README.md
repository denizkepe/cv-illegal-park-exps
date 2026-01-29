# Sidewalk Parking Detection
## An Automated Computer Vision System for Urban Parking Violation Analysis

---

## 1. Abstract

This project develops an end-to-end computer vision pipeline to automatically detect vehicles illegally parked on sidewalks. We address the challenge of distinguishing between cars *passing by* sidewalks versus cars *occupying* sidewalk space by combining:
1.  **Text-Prompted Semantic Segmentation** (SAM3) for robust sidewalk delineation.
2.  **Instance Segmentation** (YOLOv8x-seg) for precise vehicle localization.
3.  **Geometric Refinement** (Convex Hull) to handle fragmented segmentation outputs.
4.  **Spatial Intersection Analysis** to quantify encroachment.

---

## 2. Problem Statement & Motivation

Sidewalk parking is a pervasive urban issue that:
-   **Obstructs Pedestrians**: Forcing wheelchair users, parents with strollers, and visually impaired individuals onto the road.
-   **Creates Safety Hazards**: Vehicles partially blocking visibility at crosswalks.
-   **Degrades Urban Infrastructure**: Heavy vehicles damage sidewalk tiles.

**Goal**: Create an automated system to classify street images as `VIOLATION` or `LEGAL`, enabling scalable monitoring for municipalities.

---

## 3. System Architecture

The pipeline consists of three primary stages:

```mermaid
flowchart LR
    A[Input Image] --> B[Sidewalk Segmentation SAM3]
    A --> C[Vehicle Detection YOLOv8x-seg]
    B --> D[Convex Hull Refinement]
    C --> E[Contact Zone Extraction Bottom 15%]
    D --> F[Intersection Calculation]
    E --> F
    F --> G{Overlap Ratio > 20%}
    G -- Yes --> H[VIOLATION]
    G -- No --> I[LEGAL]
```

---

## 4. Technical Methodology

### 4.1 Sidewalk Segmentation

| Component | Description |
| :--- | :--- |
| **Model** | `SamGeo3` from `segment-geospatial` (Segment Anything Model 3 with geospatial extensions) |
| **Backend** | `transformers` library with CUDA acceleration |
| **Prompt Type** | Text prompt: `"sidewalk near the road"` |
| **Thresholds** | `box_threshold=0.10`, `text_threshold=0.10` |

**Challenge**: SAM3 often produces fragmented masks for linear structures like sidewalks.

**Solution**: Apply **Convex Hull** algorithm to create a continuous, enclosed region.

```python
# Pseudocode for Convex Hull refinement
contours = cv2.findContours(sam3_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
all_points = [cnt for cnt in contours if cv2.contourArea(cnt) > 100]
hull = cv2.convexHull(np.vstack(all_points))
sidewalk_mask = cv2.fillPoly(np.zeros_like(mask), [hull], 1)
```

### 4.2 Vehicle Detection & Contact Zone Estimation

| Component | Description |
| :--- | :--- |
| **Model** | `yolov8x-seg.pt` (Extra-Large Segmentation model) |
| **Target Classes** | Car (2), Motorcycle (3), Bus (5), Truck (7) |
| **Confidence Threshold** | `conf > 0.25` |

**Heuristic**: A vehicle's "ground contact" area is approximated by the **bottom 15%** of its segmentation mask. This captures the wheels and shadow region.

```python
# Contact Zone Extraction
rows_with_mask = np.where(vehicle_mask.any(axis=1))[0]
mask_height = rows_with_mask[-1] - rows_with_mask[0]
contact_top = rows_with_mask[-1] - int(mask_height * 0.15)
contact_mask = vehicle_mask.copy()
contact_mask[:contact_top, :] = 0
```

### 4.3 Violation Logic

**Formula**:
$$
\text{Overlap Ratio} = \frac{\text{Area}(Contact \cap Sidewalk)}{\text{Area}(Contact)}
$$

**Decision Rule**:
-   If $\text{Overlap Ratio} > 0.20$ → **VIOLATION**
-   Otherwise → **LEGAL**

---

## 5. Data Pipeline

### 5.1 Dataset

| Metric | Value |
| :--- | :--- |
| **Total Images** | 1,089 |
| **Train Split** | 762 (70%) |
| **Validation Split** | 163 (15%) |
| **Test Split** | 164 (15%) |
| **Classes** | `wrong` (violation), `not-wrong` (legal) |

### 5.2 Data Augmentation (for Classification Models)

Standard ImageNet normalization with:
-   Random Horizontal Flip
-   Random Rotation (±15°)
-   Color Jitter
-   Resize to 224×224

---

## 6. Model Zoo & Experiments

### 6.1 Classification Baseline (`analysis_notebook.ipynb`)

| Parameter | Value |
| :--- | :--- |
| **Architectures Tested** | ResNet-50, EfficientNet-B0/B4 |
| **Pretrained** | ImageNet weights |
| **Optimizer** | AdamW (lr=0.001, weight_decay=1e-4) |
| **Scheduler** | CosineAnnealingWarmRestarts |
| **Epochs** | 15 |
| **Early Stopping** | Patience = 5 epochs |

### 6.2 Segmentation Pipeline (`Sam3_Convex_Hull_experiment.ipynb`)

-   **Approach**: Zero-shot segmentation using text prompts.
-   **Evaluation**: Tested on 550 images.
-   **Key Insight**: Convex Hull dramatically improves recall by filling gaps in fragmented sidewalk masks.

### 6.3 Inpainting Comparison (`LaMa_experiment.ipynb`)

| Model | Pros | Cons |
| :--- | :--- | :--- |
| **LaMa** (Large Mask Inpainting) | Fast inference, lightweight (196MB) | Artifacts on complex backgrounds |
| **Stable Diffusion Inpainting** | Photorealistic results | Slow, requires significant VRAM |

**Conclusion**: Stable Diffusion is preferred for data augmentation; LaMa is suitable for real-time applications.

### 6.4 Multimodal Embeddings (`Siglip2_experiment.ipynb`)

-   **Model**: SigLIP 2 (Sigmoid Loss for Language-Image Pre-training)
-   **Use Case**: Zero-shot scene understanding and embedding generation for semantic search.

---

## 7. Privacy Pipeline (`blur_plates.ipynb`)

| Component | Description |
| :--- | :--- |
| **Model** | EasyOCR |
| **Target** | License plates (Turkish/Latin characters) |
| **Method** | Detect text regions → Apply Gaussian blur |

---

## 8. Installation

### 8.1 Prerequisites

| Requirement | Specification |
| :--- | :--- |
| **Python** | 3.8+ |
| **CUDA** | 11.8 or 12.x (recommended) |
| **GPU VRAM** | 8GB+ for SAM3/YOLOv8 inference |

### 8.2 Install Dependencies

```bash
# Core Stack
pip install torch torchvision opencv-python pandas matplotlib seaborn scikit-learn

# YOLO Object Detection
pip install ultralytics

# SAM3 Geospatial Segmentation
pip install segment-geospatial leafmap

# OCR for Privacy
pip install easyocr

# Inpainting (Optional)
pip install simple-lama-inpainting
```

---

## 9. Usage

### 9.1 Run Violation Detection Pipeline

```python
from samgeo import SamGeo3
from ultralytics import YOLO

# Initialize models
sam3 = SamGeo3(backend="transformers", device="cuda", load_from_HF=True)
yolo = YOLO("yolov8x-seg.pt")

# Process image
sam3.set_image("street.jpg")
sam3.generate_masks(prompt="sidewalk", box_threshold=0.1, text_threshold=0.1)
sidewalk_mask = apply_convex_hull(sam3.get_masks())

results = yolo("street.jpg")
contact_zones = extract_contact_zones(results, bottom_percent=0.15)

violation_detected = check_overlap(contact_zones, sidewalk_mask, threshold=0.20)
```

### 9.2 Train Classification Model

```bash
# Open and run all cells in:
analysis_notebook.ipynb
```

---

## 10. Repository Structure

```
project-all-files/
├── analysis_notebook.ipynb        # CNN classification training
├── Sam3_Convex_Hull_experiment.ipynb  # Main detection pipeline
├── Siglip2_experiment.ipynb       # Multimodal embeddings
├── LaMa_experiment.ipynb          # Inpainting comparison
├── blur_plates.ipynb              # License plate anonymization
├── sidewalk_detection_stable_diffusion_with_sam3.ipynb  # SD augmentation
└── README.md                      # This document
```

---

## 11. License

[Insert License Here]

---

## 12. Acknowledgements

-   **Segment Anything Model 3 (SAM3)** by Meta AI
-   **Ultralytics YOLOv8** for instance segmentation
-   **LaMa** by Samsung AI Center
