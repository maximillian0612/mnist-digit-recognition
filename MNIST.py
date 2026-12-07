# ============================================
# MNIST DIGIT RECOGNITION
# Training Script
# ============================================

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# ============================================
# 1. LOAD DATASET
# ============================================

(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Training images:", x_train.shape)
print("Training labels:", y_train.shape)
print("Test images:", x_test.shape)
print("Test labels:", y_test.shape)


# ============================================
# 2. VISUALIZE IMAGE
# ============================================

plt.imshow(x_train[0], cmap="gray")

plt.title(
    f"Label: {y_train[0]}"
)

plt.axis("off")
plt.show()


# ============================================
# 3. CHECK PIXEL VALUES
# ============================================

print(
    "Original minimum pixel:",
    x_train.min()
)

print(
    "Original maximum pixel:",
    x_train.max()
)


# ============================================
# 4. NORMALIZE
# ============================================

x_train = (
    x_train.astype("float32")
    / 255.0
)

x_test = (
    x_test.astype("float32")
    / 255.0
)

print(
    "Normalized minimum pixel:",
    x_train.min()
)

print(
    "Normalized maximum pixel:",
    x_train.max()
)


# ============================================
# 5. BUILD NEURAL NETWORK
# ============================================

model = models.Sequential([

    layers.Input(shape=(28, 28)),

    layers.Flatten(),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dense(
        64,
        activation="relu"
    ),

    layers.Dense(
        10,
        activation="softmax"
    )
])


# ============================================
# 6. DISPLAY MODEL
# ============================================

model.summary()


# ============================================
# 7. COMPILE MODEL
# ============================================

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)


# ============================================
# 8. TRAIN
# ============================================

history = model.fit(

    x_train,

    y_train,

    epochs=10,

    batch_size=32,

    validation_split=0.1
)


# ============================================
# 9. EVALUATE
# ============================================

test_loss, test_accuracy = model.evaluate(

    x_test,

    y_test,

    verbose=2
)


print(
    "\nTest Loss:",
    test_loss
)

print(
    "Test Accuracy:",
    test_accuracy
)


# ============================================
# 10. PREDICTIONS
# ============================================

predictions = model.predict(
    x_test,
    verbose=0
)


y_pred = np.argmax(
    predictions,
    axis=1
)


# ============================================
# 11. SHOW FIRST 20 PREDICTIONS
# ============================================

print("\nFirst 20 predictions:")

for i in range(20):

    print(
        f"Actual: {y_test[i]} | "
        f"Predicted: {y_pred[i]}"
    )


# ============================================
# 12. CONFUSION MATRIX
# ============================================

cm = confusion_matrix(
    y_test,
    y_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.arange(10)
)

disp.plot()

plt.title(
    "MNIST Confusion Matrix"
)

plt.show()


# ============================================
# 13. FIND INCORRECT PREDICTIONS
# ============================================

wrong_predictions = np.where(
    y_pred != y_test
)[0]

print(
    "\nNumber of incorrect predictions:",
    len(wrong_predictions)
)


# ============================================
# 14. DISPLAY INCORRECT PREDICTIONS
# ============================================

plt.figure(
    figsize=(10, 8)
)

for i, index in enumerate(
    wrong_predictions[:20]
):

    plt.subplot(
        4,
        5,
        i + 1
    )

    plt.imshow(
        x_test[index],
        cmap="gray"
    )

    plt.title(
        f"True: {y_test[index]}\n"
        f"Pred: {y_pred[index]}"
    )

    plt.axis("off")


plt.tight_layout()

plt.show()


# ============================================
# 15. TRAINING ACCURACY
# ============================================

plt.plot(
    history.history["accuracy"]
)

plt.plot(
    history.history["val_accuracy"]
)

plt.title(
    "Training vs Validation Accuracy"
)

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend(
    ["Training", "Validation"]
)

plt.show()


# ============================================
# 16. TRAINING LOSS
# ============================================

plt.plot(
    history.history["loss"]
)

plt.plot(
    history.history["val_loss"]
)

plt.title(
    "Training vs Validation Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend(
    ["Training", "Validation"]
)

plt.show()


# ============================================
# 17. SAVE MODEL
# ============================================

model.save(
    "mnist_digit_model.keras"
)

print(
    "\nModel saved successfully!"
)