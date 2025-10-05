import tensorflow as tf
import cv2
import numpy as np

# Load the model
model = tf.keras.models.load_model('/Users/swapnanildas/Desktop/PYTHON_ML/Glauoma_detection/model/glaucoma_model.h5')

# Function to predict a single image
def predict_image(image_path, img_size=128):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (img_size, img_size))
    img = img / 255.0  # Normalize
    img = np.expand_dims(img, axis=0)
    
    pred = model.predict(img)[0][0]
    label = 'Glaucoma' if pred > 0.5 else 'Normal'
    return label, pred

# Example usage
if __name__ == "__main__":
    image_path = '/Users/swapnanildas/Desktop/PYTHON_ML/shutterstock_716954665.jpg.webp'  # Replace with your test image
    label, probability = predict_image(image_path)
    print(f'Prediction: {label}, Confidence: {probability:.2f}')
