import numpy as np
from PIL import Image
from tensorflow.keras.datasets import mnist


# Load MNIST
(_, _), (x_test, y_test) = mnist.load_data()


# Take the first test image
image = x_test[0]

label = y_test[0]

print("Test image label:", label)


# Save image
Image.fromarray(image).save(
    "test_digit.png"
)

print("Saved test_digit.png")