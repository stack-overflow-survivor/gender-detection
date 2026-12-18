# Gender Detection

Trains a Keras face model and detects gender from webcam video in Python.

**Status:** Notebook training plus webcam script | **Stack:** Python, TensorFlow Keras, OpenCV | **Run:** `python detect_gender_webcam.py`

[What It Does](#what-it-does) · [How It Works](#how-it-works) · [Quickstart](#quickstart) · [Project Structure](#project-structure)

The training notebook builds a two class face classifier from labelled face images, and the webcam script loads the saved Keras model to label faces in live video. The dataset folder holds 1173 images in the man class and 1134 images in the woman class.

The `train.py` file in the repo is empty. Training code lives in `train.ipynb`, and trained model files ship beside the script.

## What It Does

* **Dataset loading**: Reads face images from class folders, resizes them to 96 by 96 pixels, and scales pixel values to the 0 to 1 range.
* **Train and test split**: Holds out 20 percent of the images for validation with a fixed random seed.
* **Augmentation**: Applies rotation, shifts, shear, zoom, and horizontal flips during training.
* **Model training**: Builds a Keras convolutional model for two classes and saves it as `gender_detection.keras`.
* **Webcam detection**: Detects faces in each frame, crops and resizes each face, and draws the predicted label with its confidence.
* **Training plot**: Saves a loss and accuracy plot as `plot.png`.

## How It Works

### Training notebook

The notebook loads every image under the dataset folder, assigns the label from the folder name, and converts labels to one hot form. It compiles the model with the Adam optimizer and binary cross entropy loss, trains with augmented batches, then saves the model and plots training curves.

### Webcam script

The script loads the saved model with a custom batch normalization class for compatibility, opens the default camera, and detects faces with cvlib. Each face crop is resized to the training size, scored by the model, and labelled with the higher scoring class. Pressing q closes the window and releases the camera.

## Quickstart

Install TensorFlow, OpenCV, cvlib, and NumPy in your environment, then run the webcam script from the repo root:

```bash
python detect_gender_webcam.py
```

No requirements file ships in the repo, so versions are not pinned. To retrain, open `train.ipynb` and run the cells in order from the repo root so the dataset path resolves.

## Project Structure

```text
train.ipynb                 Training notebook for the face classifier
test.ipynb                  Small model loading checks
train.py                    Empty placeholder file
detect_gender_webcam.py     Live webcam detection script
gender_detection.keras      Saved Keras model used by the script
gender_detection.h5         Saved model in HDF5 form
gender_detection.keras.backup Backup copy of the Keras model
gender_dataset_face/man/    Face images for the man class
gender_dataset_face/woman/  Face images for the woman class
plot.png                    Training loss and accuracy plot
```

## Limits And Next Steps

* **Binary labels**: The model only knows the two folder labels in the dataset and says nothing about identity beyond that training setup.
* **Unpinned environment**: Missing dependency versions can break model loading, as the custom batch normalization shim in the script shows.
* **No recorded score**: The repo holds a training plot but no written validation accuracy, so quality claims need a fresh evaluation run.
* **Next step**: Move the notebook training code into `train.py` and add a requirements file with the versions that load the saved model.

Built by Aravind Kumar. More systems at github.com/stack-overflow-survivor

Part of a public AI engineering portfolio covering serving, agents, retrieval, and evaluation.
