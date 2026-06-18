import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

def preprocess(images, labels, num_classes):

    images = np.array(images).astype('float32') / 255.0
    labels = np.array(labels)

    print("Splitting data...")

    X_train, X_val, y_train, y_val = train_test_split(
        images,
        labels,
        test_size=0.2,
        random_state=42
    )

    y_train = to_categorical(y_train, num_classes)
    y_val = to_categorical(y_val, num_classes)

    print("Train:", len(X_train))
    print("Val:", len(X_val))

    return X_train, X_val, y_train, y_val