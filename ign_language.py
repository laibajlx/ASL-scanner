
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

    