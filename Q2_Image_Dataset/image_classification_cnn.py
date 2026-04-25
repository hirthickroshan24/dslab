import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np

data=ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data=data.flow_from_directory(
    '/catdog',
    target_size=(150,150),
    batch_size=20,
    class_mode='binary',
    subset='training' # Changed to 'training' for training data
)

val_data=data.flow_from_directory(
    '/catdog',
    target_size=(150,150),
    batch_size=20,
    class_mode='binary',
    subset='validation'
)

model=tf.keras.Sequential([
    tf.keras.layers.Conv2D(32,(3,3),activation='relu',input_shape=(150,150,3)),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64,(3,3),activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(), # Added comma
    tf.keras.layers.Dense(512,activation='relu'),
    tf.keras.layers.Dense(1,activation='sigmoid')
])

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

history=model.fit(
    train_data,
    validation_data=val_data,
    epochs=5
)

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train','Validation'],loc='upper left')
plt.show()

def predict(path):
  image = tf.keras.preprocessing.image.load_img(path, target_size=(150, 150))
  image_array = tf.keras.preprocessing.image.img_to_array(image)
  image_array = image_array / 255.0 # Corrected variable name
  img_array = np.expand_dims(image_array, axis=0)

  result = model.predict(img_array)[0][0]

  # Print result
  if result > 0.5:
      print(f"🐕 It's a DOG! (Confidence: {result*100:.1f}%)")
  else:
      print(f"🐈 It's a CAT! (Confidence: {(1-result)*100:.1f}%)")