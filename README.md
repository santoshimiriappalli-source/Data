# 🌾 Rice Leaf Disease Classification Using Deep Learning

## 📌 Project Overview

This project focuses on the automatic detection and classification of rice leaf diseases using Deep Learning and TensorFlow.

The objective is to identify different rice leaf diseases from images using Convolutional Neural Networks (CNN) and transfer learning models. This system can support early disease identification and help improve agricultural productivity.

## 🎯 Objectives

- Develop a deep learning model to classify rice leaf diseases.
- Preprocess and augment rice leaf images.
- Train and evaluate multiple CNN-based architectures.
- Compare model performance using evaluation metrics.
- Predict rice leaf diseases from new images.

## 📂 Dataset Description

The dataset contains 119 rice leaf images belonging to three disease categories.

| Disease Class | Number of Images |
|---|---:|
| Brown Spot | 40 |
| Leaf Smut | 39 |
| Bacterial Leaf Blight | 40 |
| **Total** | **119** |

**Note:** The dataset does not contain a healthy rice leaf category.

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## 🧠 Deep Learning Models

The following architectures are explored:

1. Custom Convolutional Neural Network (CNN)
2. VGG16
3. ResNet50
4. MobileNetV2

Transfer learning is used to investigate whether pretrained models can improve classification performance on the dataset.

## ⚙️ Project Workflow

1. Dataset collection and extraction.
2. Image loading and preprocessing.
3. Image resizing and normalization.
4. Data augmentation.
5. Training and validation dataset preparation.
6. CNN model development.
7. Transfer learning implementation.
8. Model evaluation and comparison.
9. Rice leaf disease prediction.

## 📊 Evaluation Metrics

Model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Training and Validation Loss

## 📁 Project Structure

```text
Riceleaf_Disease/
│
├── Rice leaf disease.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── env/                 # Local environment (not uploaded)
```

## 🚀 Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/santoshimiriappalli-source/Data.git
```

### Step 2: Navigate to the project folder

```bash
cd Data
```

### Step 3: Create a virtual environment

```bash
python -m venv env
```

### Step 4: Activate the environment (Windows)

```bash
env\Scripts\activate
```

### Step 5: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `Rice leaf disease.ipynb` and execute the notebook cells.

## 🔍 Expected Outcome

The trained deep learning models classify rice leaf images into one of the three disease categories:

- Brown Spot
- Leaf Smut
- Bacterial Leaf Blight

The project also compares different deep learning architectures to understand their classification performance.

## ⚠️ Limitations

- The dataset contains only 119 images.
- Only three disease categories are included.
- No healthy leaf category is available.
- More diverse field images are required for reliable real-world performance.

## 🔮 Future Enhancements

- Increase the dataset size with real-world rice leaf images.
- Include healthy rice leaf samples.
- Explore advanced CNN and attention-based architectures.
- Develop a web application for real-time disease prediction.
- Evaluate the system under different lighting and environmental conditions.

## 👩‍💻 Author

**Miriappalli Santoshi**

Rice Leaf Disease Classification Using TensorFlow and Deep Learning.

---

⭐ If you find this project useful, consider giving the repository a star!
