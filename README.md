# Mango_classification_using_CNN

A Convolutional Neural Network (CNN) built with Keras/TensorFlow that classifies mango images into three ripeness stages: **UnRipe**, **Ripe** and **OverRipe**.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [Requirements](#requirements)
5. [Model Implementation](#model-implementation)
6. [Results](#results)
7. [Making a Prediction](#making-a-prediction)
8. [Limitations and Future Work](#limitations-and-future-work)

---

## Project Overview

Judging mango ripeness by eye is subjective and slow at scale. This project trains a small CNN to look at a photo of a mango and predict one of three classes:

| Class ID | Label    |
|----------|----------|
| 0        | UnRipe   |
| 1        | Ripe     |
| 2        | OverRipe |

The full workflow (loading data, preprocessing, balancing, training, evaluation and single-image prediction) is in the notebook `Mango__classify_CNN_Project.ipynb`, which was developed in Google Colab.

---

## Dataset

### Files

- **Image folders:** `UnRipe/`, `Ripe/` and `OverRipe/`, each holding the `.jpg` photos for that class.
- **Label file:** `mango_labels_simple.csv`, which maps every image to its class.

### Label file format

`mango_labels_simple.csv` has two columns:

| Column     | Description                                         | Example                 |
|------------|-----------------------------------------------------|-------------------------|
| `filename` | Path of the image relative to the dataset folder    | `Ripe/GUTI_140_A.jpg`   |
| `label`    | Ripeness class of that image                        | `Ripe`                  |

### Class distribution

The dataset contains **975 labelled images** and is **heavily imbalanced**:

| Class    | Images | Share  |
|----------|--------|--------|
| UnRipe   | 911    | 93.4%  |
| Ripe     | 43     | 4.4%   |
| OverRipe | 21     | 2.2%   |
| **Total**| **975**| 100%   |

This imbalance is the main challenge of the project, and much of the model design (balancing and data augmentation) exists to deal with it.

### Train / test split

The data is split **80% / 20%** using `train_test_split` with `stratify` and `random_state=42`. Stratification keeps the class proportions the same in both sets.

| Set   | Images | UnRipe | Ripe | OverRipe |
|-------|--------|--------|------|----------|
| Train | 780    | 729    | 34   | 17       |
| Test  | 195    | 182    | 9    | 4        |

---

## Project Structure

```
Mango_classification_using_CNN/
│
├── Mango__classify_CNN_Project.ipynb   # Full code: preprocessing, training, evaluation
├── mango_labels_simple.csv             # Image filename -> label mapping
├── UnRipe/                             # UnRipe mango images
├── Ripe/                               # Ripe mango images
├── OverRipe/                           # OverRipe mango images
└── README.md
```

---

## Requirements

- Python 3.x
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- scikit-learn

Install with:

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn
```

The notebook mounts Google Drive and reads data from `DATA_DIR`. If you run it elsewhere, update this line to point to your local dataset folder:

```python
DATA_DIR = "/content/drive/MyDrive/CNN_Project/Mango_pj"
```

---

## Model Implementation

### 1. Loading the data

The CSV is read with Pandas. For every filename, the image is opened, **resized to 128 x 128** (so all inputs have the same shape) and converted into a NumPy array of shape `(128, 128, 3)`.

### 2. Preprocessing

- **Rescaling:** pixel values are divided by 255 so they lie between 0 and 1.
- **Label encoding:** class names are mapped to integers (`UnRipe=0`, `Ripe=1`, `OverRipe=2`) and then **one-hot encoded** (for example, Ripe becomes `[0, 1, 0]`).

### 3. Handling class imbalance

Because UnRipe images dominate, the training set is **balanced to 200 images per class**:

- UnRipe (too many): 200 images are randomly sampled.
- Ripe and OverRipe (too few): images are randomly repeated until 200 is reached.

The balanced set has 600 training images (`[200, 200, 200]`).

### 4. Data augmentation

Repeating images alone would make the model memorise them. To avoid this, augmentation layers sit at the start of the model and randomly change each image every time it is seen:

| Layer                                  | Effect                              |
|----------------------------------------|-------------------------------------|
| `RandomFlip("horizontal_and_vertical")`| Random left-right / up-down flips   |
| `RandomRotation(0.1)`                  | Rotation up to about 36 degrees     |
| `RandomZoom(0.1)`                      | Zoom in or out by up to 10%         |

These layers are only active during training.

### 5. Architecture

| # | Layer                              | Purpose                                      |
|---|------------------------------------|----------------------------------------------|
| 1 | Augmentation (Flip, Rotation, Zoom)| Make repeated images look different          |
| 2 | `Conv2D(16, 3, relu)` + `MaxPooling2D(2)` | Learn low-level features (edges, colour) |
| 3 | `Conv2D(32, 3, relu)` + `MaxPooling2D(2)` | Learn mid-level patterns                 |
| 4 | `Conv2D(64, 3, relu)` + `MaxPooling2D(2)` | Learn higher-level features              |
| 5 | `Flatten`                          | Convert feature maps to a vector             |
| 6 | `Dropout(0.4)`                     | Reduce overfitting                           |
| 7 | `Dense(128, relu)`                 | Combine features                             |
| 8 | `Dense(3, softmax)`                | Output probability for each of the 3 classes |

### 6. Training configuration

| Setting      | Value                        |
|--------------|------------------------------|
| Loss         | `categorical_crossentropy`   |
| Optimizer    | `rmsprop`                    |
| Metric       | `accuracy`                   |
| Epochs       | 30                           |
| Batch size   | 32                           |
| Input size   | 128 x 128 x 3                |

During training, accuracy rose from about 37% in epoch 1 to roughly 90-95% by the final epochs (training accuracy on the balanced set).

---

## Results

The model was evaluated on the untouched 20% test set (195 images).

**Test accuracy: 78.46%**

| Class    | Precision | Recall | F1-score | Support |
|----------|-----------|--------|----------|---------|
| UnRipe   | 0.98      | 0.79   | 0.88     | 182     |
| Ripe     | 0.32      | 0.78   | 0.45     | 9       |
| OverRipe | 0.08      | 0.50   | 0.13     | 4       |
| **Weighted avg** | 0.93 | 0.78 | 0.84 | 195   |

**How to read these numbers:** the model finds most Ripe mangoes (recall 0.78) and half of the OverRipe ones, but it also labels many UnRipe mangoes as Ripe or OverRipe, which lowers precision for those two classes. With only 9 Ripe and 4 OverRipe test images, the Ripe and OverRipe scores are also very noisy, so overall accuracy alone should not be treated as the full picture.

---

## Making a Prediction

After training, classify a single image like this:

```python
path = "path/to/mango_image.jpg"

img = keras.utils.load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
img = keras.utils.img_to_array(img) / 255.0   # same preprocessing as training
img = np.expand_dims(img, 0)                  # (128,128,3) -> (1,128,128,3)

pred = model.predict(img)
print(classes[pred.argmax()])                 # e.g. "OverRipe"
```

---

## Limitations and Future Work

- **Very few Ripe and OverRipe images** (43 and 21). Collecting more of these is the most effective improvement.
- **Oversampling duplicates images** instead of adding new information. Class weights or collecting new data would be better options.
- **Training accuracy (about 90%+) is higher than test accuracy (78%)**, which suggests overfitting on the repeated minority images.
- Ideas to try: transfer learning (e.g. MobileNetV2, ResNet), a validation split with early stopping and `ModelCheckpoint`, a confusion matrix, and saving the trained model for deployment.

---

## Author

**Ayush**
