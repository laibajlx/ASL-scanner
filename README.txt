1. Laiba Jalil UNI: lj2645

2. Answer to questions: 

   (1) One hot encoding is a way of representing labels in a format that the model can understand. Instead of using one number for a letter we create a list of zeros with a one in the position of the correct letter. This is important because the model needs to know which class is the correct answer when learning. In my code I used `to_categorical(labels, num_classes=25)` to convert the labels into this format.

   (2) Dropout randomly turns off some neurons while the model is training. This helps prevent overfitting which happens when a model becomes really good at recognizing the images it trained on but struggles with new images. By turning off some neurons the model has to learn patterns in different ways instead of relying on the same ones every time. I used `Dropout(0.3)` which means 30% of the neurons in that layer are randomly turned off during training.

   (3) ReLU and sigmoid are both activation functions that determine what information gets passed through the model. ReLU turns negative values into zero and keeps positive values as they are. Sigmoid takes any value and converts it into a number between zero and one. ReLU is often used in hidden layers because it is simpler and helps the model learn faster. In my model I used ReLU in the convolutional layers and the dense hidden layer.

   (4) Softmax helps the model make its final prediction by converting the outputs into probabilities that add up to 1 which allows the model to compare the probabilities for each possible letter and choose the one with the highest probability. I used `Dense(25, activation='softmax')` because the dataset uses 25 possible label values.

   (5) The input image has dimensions of 100 × 100 × 1. The convolution layer uses 16 filters with a 5 × 5 kernel and a stride of 1 with no padding.

   To calculate the convolution output I subtract the kernel size from the input size and add 1.

   100 - 5 + 1 = 96

   The convolution output is **96 × 96 × 16** because there are 16 filters.

   The max pooling layer uses a 2 × 2 pool which reduces the height and width by half.

   96 ÷ 2 = 48

   The max pooling output is **48 × 48 × 16**.

   (6) My final validation accuracy was about 100% while my test accuracy was 92.37%. The validation accuracy was higher because the validation images came from `train.csv` which contains different variations of the original hand gesture images. Some of these images are very similar to the ones the model trained on. This makes it easier for the model to recognize patterns in the validation set. The test images are separate and more unfamiliar to the model. From this I learned that testing on new data is important because a model can perform really well during training but still make mistakes on images it has never seen before.

3. For this assignment I built a CNN to recognize hand gestures representing letters in sign language. I used two convolutional layers with 32 and 64 filters to help the model identify patterns in the images. After each convolutional layer I added max pooling to reduce the image size while keeping important features. I then used a flatten layer to turn the extracted features into a format the dense layer could process. The dense layer has 128 neurons and uses ReLU to help the model learn more complex patterns. I also added dropout at 0.3 to help prevent overfitting. For the output layer I used 25 neurons with softmax so the model could predict the correct label. I normalized the pixel values by dividing them by 255 and split the training data into 80% for training and 20% for validation. I trained the model for 30 epochs using the Adam optimizer and categorical crossentropy loss. After training I tested the model on the separate test dataset and achieved a final accuracy of 92.37%.
