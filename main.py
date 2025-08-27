import tensorflow as tf
from tensorflow.keras import models, layers
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Dense, Flatten
import matplotlib.pyplot as plt

# Step 2: Load the MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Step 3: Normalize the data (scale pixel values from 0-255 to 0-1)
x_train = x_train / 255.0
x_test = x_test / 255.0

# Step 4: Convert labels to one-hot encoding
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)


# Step 5: Build the model
model=models.Sequential(
      [
       Flatten(input_shape=(28, 28)),   # Flatten 28x28 image → 784 vector
       Dense(128, activation='relu'),   # Hidden layer with 128 neurons
       Dense(10, activation='softmax')  # Output layer (10 classes for digits 
     ]
)


# Step 6: Compile the model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Step 7: Train the model
model.fit(x_train, y_train, epochs=5, batch_size=32, validation_split=0.1)

# Step 8: Evaluate on test data
loss, accuracy = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {accuracy:.4f}")