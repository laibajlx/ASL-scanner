
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

import keras
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout


class SignLanguage:
    def __init__(self):
        self.model = None

        self.data = {
            "train": None,
            "test": None
        }

        self.create_model()

    def create_model(self):
        """
        Create and compile the CNN model.
        """

        model = Sequential([
            keras.Input(shape=(28, 28, 1)),

            Conv2D(32, (3, 3), activation='relu', padding='same'),
            MaxPooling2D((2, 2)),

            Conv2D(64, (3, 3), activation='relu', padding='same'),
            MaxPooling2D((2, 2)),

            Conv2D(128, (3, 3), activation='relu', padding='same'),

            Flatten(),

            Dense(128, activation='relu'),
            Dropout(0.3),

            Dense(25, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss=keras.losses.categorical_crossentropy,
            metrics=['accuracy']
        )

        self.model = model

    def prepare_data(self, images, labels):
        """
        Normalize and reshape images, one-hot encode
        labels, and create training/validation sets.
        """

        images = images.astype('float32') / 255.0
        images = images.reshape(-1, 28, 28, 1)

        labels = to_categorical(labels, num_classes=25)

        x_train, x_val, y_train, y_val = train_test_split(
            images,
            labels,
            test_size=0.2,
            random_state=42,
            stratify=np.argmax(labels, axis=1)
        )

        self.data = {
            "train": (x_train, y_train),
            "test": (x_val, y_val)
        }

    def train(self, batch_size: int = 128,
              epochs: int = 30, verbose: int = 1):
        """
        Train the model and return its history.
        """

        x_train, y_train = self.data["train"]
        x_val, y_val = self.data["test"]

        history = self.model.fit(
            x_train,
            y_train,
            batch_size=batch_size,
            epochs=epochs,
            verbose=verbose,
            validation_data=(x_val, y_val)
        )

        return history
