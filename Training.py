import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras import optimizers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Activation
from tensorflow.keras.preprocessing import image
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm
from dataset_index import CLASSES, index

class_names = list(CLASSES)
tar = len(CLASSES)


def load_dataset(split):
    rows = index("dataset", split)
    np.random.default_rng(42).shuffle(rows)
    paths, labels = zip(*rows)
    return paths, to_categorical(labels, tar)


train_files, train_targets = load_dataset("Train")
test_files, test_targets = load_dataset("Test")

# Convert image paths to tensors
def path_to_tensor(img_path, width=224, height=224):
    img = image.load_img(img_path, target_size=(width, height))
    x = image.img_to_array(img)
    return np.expand_dims(x, axis=0)

def paths_to_tensor(img_paths, width=224, height=224):
    list_of_tensors = [path_to_tensor(img_path, width, height) for img_path in tqdm(img_paths)]
    return np.vstack(list_of_tensors)

# Pre-process the data for Keras (normalize)
train_tensors = paths_to_tensor(train_files).astype('float32') / 255
test_tensors = paths_to_tensor(test_files).astype('float32') / 255

# Model setup
img_width, img_height = 224, 224
batch_size = 10
epoch = 10

# Model architecture
model = Sequential()


# First Convolutional Layer
model.add(Conv2D(32, (2, 2), padding='same', input_shape=(img_width, img_height, 3)))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Second Convolutional Layer
model.add(Conv2D(64, (2, 2), padding='same'))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))


### Flattening the 3D output to 1D
model.add(Flatten())
##
### Dense Layer with 256 neurons
model.add(Dense(256))
model.add(Activation("relu"))
model.add(Dropout(0.5))

# Output Layer with softmax activation for classification
model.add(Dense(tar, activation='softmax'))

# Compile the model
model.compile(loss='categorical_crossentropy',
              optimizer=optimizers.RMSprop(learning_rate=0.0004),
              metrics=['accuracy'])

# Model summary
model.summary()

# Train the model with validation split
history = model.fit(train_tensors, train_targets, validation_split=0.3, epochs=epoch, batch_size=batch_size)

# Save the model
model.save('retrained.keras')

# Function to plot training history
def show_history_graph(history):
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    plt.savefig("accuracy.png", bbox_inches="tight")
    plt.close()

# Show the accuracy graph
show_history_graph(history)

# Evaluate the model on the test dataset
test_loss, test_acc = model.evaluate(test_tensors, test_targets, verbose=0)
print(f'Test Accuracy: {test_acc * 100:.2f}%')



# Get predictions from the model
test_predictions = model.predict(test_tensors)
test_predictions_classes = np.argmax(test_predictions, axis=1)

# Get the true labels
test_true_classes = np.argmax(test_targets, axis=1)

# Compute the confusion matrix
cm = confusion_matrix(test_true_classes, test_predictions_classes)

# Plot the confusion matrix using seaborn
plt.figure(figsize=(10, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.savefig("confusion_matrix.png", bbox_inches="tight")
plt.close()



# Generate classification report (precision, recall, f1-score, support)
report = classification_report(test_true_classes, test_predictions_classes, target_names=class_names)

# Print the classification report
print("Classification Report:\n", report)