# POTATO-LEAF-DISEASE-DETECTION-USING-CNN
Potato Leaf Disease Classification using CNN
📌 Project Overview
Potato plants are affected by several diseases that can significantly
reduce crop yield and cause economic losses for farmers. Early detection
of diseases can help farmers take timely action and reduce crop damage.
This project uses a Convolutional Neural Network (CNN) to classify
potato leaf images into three categories:
🍃 Potato Healthy Leaf
🦠 Potato Early Blight
🦠 Potato Late Blight
The model is trained using images from the PlantVillage dataset and
is also tested on new, unseen potato leaf images.
---
🎯 Problem Statement
Early Blight and Late Blight are two major diseases affecting potato
plants. Identifying these diseases manually can be difficult and
time-consuming.
The goal of this project is to build an image classification model that
can automatically identify the condition of a potato leaf from an image.
---
🧠 Classes
The model performs three-class classification:
Class                 Description
---
Potato Early Blight   Leaf affected by Early Blight
Potato Late Blight    Leaf affected by Late Blight
Potato Healthy Leaf   Healthy potato leaf
---
🛠️ Technologies Used
Python
TensorFlow
Keras
CNN (Convolutional Neural Network)
NumPy
Pandas
Matplotlib
Kaggle PlantVillage Dataset
Jupyter Notebook / Google Colab
---
📂 Dataset
The project uses the PlantVillage dataset available on Kaggle.
Dataset: https://www.kaggle.com/datasets/arjuntejaswi/plant-village
The relevant potato leaf categories are:
Potato___Early_blight
Potato___Late_blight
Potato___healthy
---
🔄 Project Workflow
``` text
Dataset
   ↓
Load Images
   ↓
Visualize Images
   ↓
Train / Validation Split
   ↓
Image Preprocessing
   ↓
Data Augmentation
   ↓
Build CNN Model
   ↓
Train Model
   ↓
Evaluate Performance
   ↓
Test on New Images
   ↓
Disease Prediction
```
---
🚀 Implementation Steps
1. Import Libraries and Load Data
The required Python libraries are imported and the potato leaf images
are loaded from the dataset using TensorFlow/Keras.
`image_dataset_from_directory()` is used to automatically load images
and assign labels based on the directory structure.
2. Visualize the Dataset
Sample images are displayed to verify that the images and their
corresponding labels are loaded correctly.
This also helps understand the visual differences between healthy leaves
and diseased leaves.
3. Split the Dataset
The dataset is divided into:
Training set -- used to train the CNN model.
Validation set -- used to evaluate the model on images that were
not directly used for training.
4. Image Preprocessing
The images are prepared before being passed to the CNN.
The preprocessing includes:
Resizing images to a consistent size
Rescaling pixel values
Normalization
Data augmentation
Data augmentation helps the model generalize better by exposing it to
slightly different versions of the training images.
5. Build the CNN Model
A Convolutional Neural Network is built using TensorFlow/Keras.
The model uses:
Convolutional (`Conv2D`) layers
Max Pooling (`MaxPooling2D`) layers
Feature extraction layers
Dense layers
Output layer for three-class classification
The model is compiled using:
Optimizer: Adam
Loss Function: Sparse Categorical Crossentropy
Metric: Accuracy
6. Train and Evaluate the Model
The CNN is trained using the training dataset.
During training, the following metrics are monitored:
Training Accuracy
Validation Accuracy
Training Loss
Validation Loss
These metrics help identify whether the model is learning effectively
and whether overfitting is occurring.
7. Predict New Images
After training, the model is tested on new potato leaf images that were
not part of the original dataset.
The model predicts one of the following:
``` text
Potato Early Blight
Potato Late Blight
Potato Healthy Leaf
```
---
📊 Model Performance
Add your final model results here after training.
Example:
``` text
Training Accuracy: XX%
Validation Accuracy: XX%
```
> Replace `XX%` with the actual accuracy obtained from your model.
You can also add screenshots of your accuracy/loss graphs to the
repository.
---
📁 Suggested Project Structure
``` text
Potato-Leaf-Disease-Classification-using-CNN/
│
├── README.md
├── Potato_Leaf_Disease_Classification.ipynb
│
├── images/
│   ├── sample_leaf.jpg
│   ├── accuracy_graph.png
│   └── loss_graph.png
│
└── Unknown Leaf/
    └── test_images/
```
Dataset files do not need to be uploaded to GitHub if they are large.
Add instructions for downloading the dataset instead.
---
🔮 Future Improvements
The project can be improved by:
Using transfer learning models such as MobileNetV2, ResNet50, or
EfficientNet
Increasing the size and diversity of the training dataset
Applying more advanced image augmentation techniques
Improving model accuracy and reducing overfitting
Deploying the model as a web or mobile application
Building a simple interface where farmers can upload a leaf image
and receive a disease prediction
---
💡 Applications
This project can be used as a foundation for:
Automated crop disease detection
Smart agriculture applications
Farmer assistance systems
Agricultural monitoring systems
AI-based plant health analysis
---
👨‍💻 Author
Prajwal Kurdekar
Bachelor of Engineering -- Electronics and Communication Engineering
---
📜 Disclaimer
This project is developed for educational and research purposes. The
predictions should not be considered a replacement for professional
agricultural or plant pathology advice.
---
⭐ If you find this project useful
Consider giving the repository a ⭐ on GitHub!
