# 🔢 MNIST Handwritten Digit Recognition

A neural network that reads handwritten digits (0–9), trained on MNIST and
served through a Streamlit app: upload a photo of a digit and get the
prediction with its confidence.

## Overview

| | |
|---|---|
| **Task** | Multiclass image classification (10 classes) |
| **Model** | Fully connected network (MLP), Keras |
| **Dataset** | MNIST, 60,000 train / 10,000 test grayscale 28×28 images |
| **Test accuracy** | **97.58%** (9,758 / 10,000 correct) |
| **Test loss** | 0.1030 |

## Model

```
28×28 image → Flatten (784) → Dense 128, ReLU → Dense 64, ReLU → Dense 10, Softmax
```

- Pixels normalized from 0–255 to 0–1
- Adam optimizer, sparse categorical cross-entropy
- 10 epochs, batch size 32, 10% validation split

## Results

| Metric | Value |
|---|---:|
| Final training accuracy | 99.36% |
| Final validation accuracy | 97.92% |
| **Test accuracy** | **97.58%** |
| Misclassified test images | 242 |

The ~1.8-point gap between training and test accuracy shows mild
overfitting. That's expected for a plain MLP, which flattens the image and
throws away spatial structure. A CNN (see Project 5) keeps that structure
and typically pushes MNIST above 99%.

The training script also plots a **confusion matrix** and lists the
misclassified digits so you can see where the model gets confused.

## Streamlit app

`app.py` takes an uploaded image, converts it to grayscale, inverts it
when needed (MNIST digits are white on black), resizes it to 28×28, and
shows the predicted digit with class probabilities.

## Project structure

```
├── MNIST.py                  # load data, train, evaluate, error analysis
├── app.py                    # Streamlit inference app
├── create_test_image.py      # saves a sample MNIST digit as test_digit.png
├── mnist_digit_model.keras   # trained model
├── test_digit.png            # sample input for the app
├── Notebooks/exploration.ipynb
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python MNIST.py              # train + evaluate (saves mnist_digit_model.keras)
streamlit run app.py         # open the app, upload test_digit.png to try it
```

## Tech stack

Python · TensorFlow/Keras · NumPy · scikit-learn · Matplotlib · Streamlit · Pillow

---

*Project 1 of my Summer 2026 AI/ML portfolio.*
