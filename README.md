# Facial Feature Recognition and Image Retrieval Models

## 1. Project Introduction and Aim

This project develops facial-feature recognition and image-retrieval systems for an online-dating recommendation context. Given a set of images representing an individual's facial preferences, the project aims to identify and retrieve a visually similar individual from a database.

The project uses supervised classification to label facial characteristics and an unsupervised convolutional autoencoder to extract facial representations and retrieve the closest matching image.

The repository stores the exported model archives:

- `Age Model-20231214T191025Z-001.zip`
- `Beard Model-20231214T190606Z-001.zip`
- `Ethnicity Model-20231214T190603Z-001.zip`
- `Hair Model-20231214T190600Z-001.zip`

Each archive contains a TensorFlow SavedModel with `saved_model.pb`, Keras metadata, asset, and variable files.

## 2. Data Used

The project report describes an initial dataset containing approximately 200,000 unsupervised face images. The preprocessing stage transformed images to RGB, resized retained images to 224×224, and cropped detected faces.

The preprocessing removed:

- Images of individuals under age 21, using a pre-trained age classifier for the initial screening.
- Black-and-white images.
- Duplicate images.
- Images containing more than one face.

Black-and-white detection used Euclidean distance, and duplicate detection used perceptual and difference hashes. Face detection and cropping used Haar Cascades.

Because the initial data did not contain labels, the team manually labeled approximately 800 images for hair color, skin color, beard presence, and approximate age. It later used a separate labeled dataset of celebrity images containing physical-feature labels.

## 3. Models and Methods Used

### Facial-feature classifiers

The repository's four archived SavedModels correspond to age, beard, ethnicity, and hair classification. The report describes creating CNN classifiers that handle individual labels separately after an initial multi-label CNN did not work correctly.

The supervised CNN work achieved approximately 90% training accuracy in one stage, but further predictions on unseen images were not reliable enough for the project’s evaluation and the team therefore did not rely on that labeled-output approach for final image retrieval.

### Convolutional autoencoder

The main image-retrieval method is a convolutional autoencoder:

- The encoder consists of four convolutional layers alternated with 2×2 max pooling.
- The bottleneck representation has a size of 8×8×64.
- The decoder mirrors the encoder using convolutional layers and 2×2 upsampling.
- The model processes 224×224×3 RGB image arrays.
- Encoded representations are stored for database images.
- Euclidean distance identifies the closest encoded representation for a testing image.

In an initial CIFAR-10 test, the autoencoder reached a Mean Squared Error validation loss of 0.002 over 10 epochs.

The project’s evaluation method compared the facial labels of each testing image with the retrieved output image, both with and without weighted label scores. Running the retrieval model on sets of five testing images produced a mean performance measure of approximately 75%.

## 4. Project Conclusions

The retrieved images were qualitatively considered similar to the supplied images. The model performed relatively well at gender recognition, rarely returning a visibly mismatched gender for homogeneous-gender image sets.

The report identifies posture, hairline, and hairstyle as influential factors that can outweigh the intended facial features during retrieval. Consequently, similarity can depend on non-facial or pose-related characteristics even when the encoded model recognizes gender patterns.

The supplied source material reports no larger, independently validated final accuracy beyond the approximately 75% evaluation result and does not document complete quantitative conclusions for every classifier. This README therefore does not add benchmark figures that are not stated in the report.

## Running Locally

1. Install dependencies: `python -m pip install -r requirements.txt`
2. Verify the exported model archives: `python verify_models.py`
3. Load an archive with: `python inference.py "Age Model-20231214T191025Z-001.zip"`

The ZIP files contain TensorFlow SavedModels but not the original labeled image data or training notebook. `model_labels.json` is an explicit placeholder and must receive the correct output class names before end-to-end image classification can be implemented. The original report is included as `Deep_learning_for_computer_vision.pdf`.
