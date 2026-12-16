# Lane direction classification (ECE 5554 Computer Vision)

Final project with my teammate Jonathan, plus my homework for the course.

![confusion matrix](Final%20Project/outputs/confusion_matrix.png)

Test results on 363 images. Rows are the true class, columns are what the model predicted.

The idea: driver-assistance systems usually depend on pricey sensors, so we wanted to see how far a single camera and a small CNN could get. The model looks at one dashcam image and says whether the lane ahead is straight or curving.

![curved lane, predicted curve](Final%20Project/outputs/vis/sample_15_idx_82_gt_curve_pred_curve.png)

## Results

On 363 test images we got 87.1% accuracy.

| | Precision | Recall | F1 |
|---|---|---|---|
| Straight | 0.908 | 0.924 | 0.916 |
| Curve | 0.744 | 0.701 | 0.722 |

Curves are harder, partly because there are about three times fewer of them in the data.

## What we did

- Labels: TuSimple only gives lane points, so we fit a quadratic to each lane and used the curvature to label 3,626 frames as straight or curve (`generate_curvature_labels.py`).
- Model: LaneNet-style network in `model.py`. A pretrained ResNet-18 encoder feeds two heads: a decoder for a lane mask and a small classifier for straight/curve.
- Training: BCE loss on the mask plus cross-entropy on the class (weighted 2x), Adam, stratified 80/10/10 split (`train.py`, `dataset.py`).
- Evaluation: `evaluate.py` prints the confusion matrix and per-class scores. The `visualize_*` scripts save examples, including the mistakes in `outputs/vis_errors/`.

The segmentation branch didn't really work. Lane pixels are such a small part of each image that it learned to predict almost nothing. The classifier was fine though. If I kept going I'd clean up the labels and smooth predictions across video frames.

## Files

- `Final Project/`: code, slides, trained weights and output images
- `Homework1` to `Homework5`: course homework notebooks

The TuSimple data isn't included since it's over 20 GB.
