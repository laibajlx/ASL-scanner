1. Laiba Jalil UNI: lj2645

2. Answer to questions: 

   (1) One hot encoding is a way of representing labels in a format that the model can understand. Instead of using one number for a letter we create a list of zeros with a one in the position of the correct letter. This is important because the model needs to know which class is the correct answer when learning. In my code I used `to_categorical(labels, num_classes=25)` to convert the labels into this format.

   (2) Dropout randomly turns off some neurons while the model is training. This helps prevent overfitting which happens when a model becomes really good at recognizing the images it trained on but struggles with new images. By turning off some neurons the model has to learn patterns in different ways instead of relying on the same ones every time. I used `Dropout(0.3)` which means 30% of the neurons in that layer are randomly turned off during training.

   