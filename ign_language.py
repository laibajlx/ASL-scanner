import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

import keras
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout
from keras.layers import BatchNormalization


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

            Conv2D(64, (3, 3), activation='relu', padding='same'),
            MaxPooling2D((2, 2)),

            Conv2D(128, (3, 3), activation='relu', padding='same'),
            MaxPooling2D((2, 2)),

            Conv2D(256, (3, 3), activation='relu', padding='same'),

            Flatten(),

            Dense(128, activation='relu'),
            Dropout(0.4),

            Dense(25, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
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
            test_size=0.15,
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

    def predict(self, data):
        """
        Predict integer class labels for test images.
        """

        data = data.astype('float32') / 255.0
        data = data.reshape(-1, 28, 28, 1)

        predictions = self.model.predict(data, verbose=0)

        return np.argmax(predictions, axis=1)

    def visualize_data(self, data):
        """
        Visualize the hand gestures.
        """
        if data is None:
            return

        nrows, ncols = 5, 5
        fig, axs = plt.subplots(
            nrows, ncols,
            figsize=(10, 10),
            sharex=True,
            sharey=True
        )

        plt.subplots_adjust(wspace=0, hspace=0)

        for i in range(nrows):
            for j in range(ncols):
                axs[i][j].imshow(
                    data[0][i*ncols+j].reshape(28, 28),
                    cmap='gray'
                )
                axs[i][j].axis('off')

        plt.show()

    def visualize_accuracy(self, history):
        """
        Plot training and validation accuracy.
        """
        if history is None:
            return

        plt.plot(history.history['accuracy'])
        plt.plot(history.history['val_accuracy'])
        plt.title("Accuracy")
        plt.xlabel('epoch')
        plt.ylabel('accuracy')
        plt.legend(['train', 'validation'])
        plt.show()


# GRADING SCRIPT - DO NOT MODIFY

if __name__ == "__main__":
    train = pd.read_csv('train.csv')
    test = pd.read_csv('test.csv')

    train_labels = train['label'].values
    test_labels = test['label'].values

    train.drop('label', axis=1, inplace=True)
    test.drop('label', axis=1, inplace=True)

    num_classes = int(test_labels.max() + 1)
    train_images, test_images = train.values, test.values

    print(
        train_images.shape,
        train_labels.shape,
        test_images.shape,
        test_labels.shape
    )

if __name__ == "__main__":
    my_model = SignLanguage()
    my_model.prepare_data(train_images, train_labels)

if __name__ == "__main__":
    my_model.visualize_data(my_model.data["train"])

if __name__ == "__main__":
    history = my_model.train(epochs=30, verbose=1)
    my_model.visualize_accuracy(history)

if __name__ == "__main__":
    y_pred = my_model.predict(test_images)
    accuracy = accuracy_score(test_labels, y_pred)
    print(accuracy)