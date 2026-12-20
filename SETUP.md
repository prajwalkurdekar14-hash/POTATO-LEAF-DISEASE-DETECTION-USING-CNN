# Potato leaf disease detection using CNN

A desktop app that classifies a photo of a potato leaf as **late blight**, **healthy**, or **early blight**. Select a photo to preview it, see the predicted class, and open a brief description. This academic prototype always chooses one of the three classes, even for unrelated images. It cannot confirm a diagnosis.

## Run the app

Use Python 3.10 on a desktop with Tkinter. Run these commands from the directory containing this README.

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux (use this instead of the Windows command)
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

Copy your trusted original `trained_model_DNN1.h5` into this directory, or train a model below. The original model, dataset and optional `photo.jpg` background are separate local files. The app uses a plain background when the photo is absent.

```sh
python testing.py trained_model_DNN1.h5
```

Choose **Start**, then **Choose Image**. Select a JPG or PNG. Choose **Next** for class details.

## Train and evaluate

Copy the original dataset into the project directory, preserving names and capitalization.

| Folder | Images | 0 | 1 | 2 |
| --- | ---: | --- | --- | --- |
| dataset/Train | 900 | Late blight | Healthy | Early blight |
| dataset/Test | 300 | Early blight | Healthy | Late blight |

The two splits reverse the folder numbers for early and late blight. The loader uses the original filename markers `RS_LB`, `Potato_healthy`, and `RS_Early.B` to align labels with the app. It rejects ambiguous or unknown names. For a different dataset, update the mapping in `dataset_index.py` first.

```sh
python dataset_index.py
python Training.py
python testing.py retrained.keras
```

Training reserves 30% of the shuffled training images for validation. The script saves a new model, an accuracy plot and a confusion matrix. It prints test accuracy and a per-class precision, recall and F1 report. Repeated runs replace the generated files. The original H5 remains untouched.

## Model

The input is a 224 × 224 RGB image scaled to [0, 1]. Two convolution blocks use 32 and 64 filters with 2 × 2 kernels, ReLU and max pooling. A flattened feature map feeds a 256-unit dense layer, 50% dropout, and a three-class softmax. Training uses RMSprop at 0.0004 for 10 epochs with batches of 10.

## Evaluation status

All 1,200 files decoded successfully. Each class has 300 training and 100 test images. No byte-identical files were shared between splits. Augmented versions of the same source image may still overlap. Verify source-image separation before reporting generalization. The earlier evaluation used conflicting folder IDs, so no accuracy figure is claimed here. The original model metadata reports Keras 2.10.0. The suggested environment and full training and prediction workflow still need a runtime check.
