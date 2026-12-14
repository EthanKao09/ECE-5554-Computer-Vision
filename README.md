# Low-Cost Lane Direction Classification

**ECE 5554 Computer Vision · Final project · Ethan Kao & Jonathan**

A lightweight, edge-deployable alternative to the expensive sensors behind driver-assistance systems: a single dashcam image goes in, and the model says whether the road ahead is **straight or curving**.

![Sample prediction: curved lane, predicted curve](Final%20Project/outputs/vis/sample_15_idx_82_gt_curve_pred_curve.png)

## Results

Tested on 363 held-out images:

| Metric | Straight | Curve | Macro avg |
|---|---|---|---|
| Precision | 0.908 | 0.744 | 0.826 |
| Recall | 0.924 | 0.701 | 0.813 |
| F1-score | 0.916 | 0.722 | 0.819 |

**Overall accuracy: 87.1%**

## How it works

1. **Labels from geometry.** Lane annotations from the [TuSimple](https://github.com/TuSimple/tusimple-benchmark) dataset are fit with quadratic curves to estimate road curvature, producing a straight/curve label for 3,626 frames (`generate_curvature_labels.py`).
2. **Model.** A LaneNet-inspired network (`model.py`):
   - ResNet-18 encoder (ImageNet pretrained)
   - Upsampling decoder for a lane segmentation mask
   - Classification head for straight vs. curve
3. **Training.** Joint loss (BCE for segmentation + 2× weighted cross-entropy for curvature), Adam, stratified 80/10/10 split (`train.py`, `dataset.py`).
4. **Evaluation and error analysis.** Confusion matrix, per-class metrics, and visualizations of correct and misclassified frames (`evaluate.py`, `visualize_*.py`, `outputs/vis_errors/`).

**What didn't work:** the segmentation branch collapsed because lane pixels are a tiny fraction of each image (class imbalance). Classification stayed reliable. Next steps would be refined labels, temporal smoothing across video frames and a stronger backbone.

## Repo layout

```
Final Project/      Model, training, evaluation and visualization code
  outputs/          Trained weights, sample predictions, misclassified examples
  Final_Project_Designed_Presentation.pptx
Homework1-5/        Image filtering, edges, features, geometry (Jupyter notebooks)
```

**Tech:** Python · PyTorch · torchvision · scikit-learn · pandas · PIL

The TuSimple dataset is not included (over 20 GB).
