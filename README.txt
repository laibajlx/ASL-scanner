1. Laiba Jalil UNI: lj2645

2. Answer to questions: 

   (1) One hot encoding is a way of representing labels in a format that the model can understand. Instead of using one number for a letter we create a list of zeros with a one in the position of the correct letter. This is important because the model needs to know which class is the correct answer when learning. In my code I used `to_categorical(labels, num_classes=25)` to convert the labels into this format.

   