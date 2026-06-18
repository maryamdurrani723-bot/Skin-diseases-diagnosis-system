import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

MODEL_PATH  = "models/saved/skin_model.h5"
IMG_SIZE    = (224, 224)

# Class names — automatically load hongi
import os
class_names = sorted(os.listdir("data/raw/train"))

model = load_model(MODEL_PATH)

def predict_image(img_path):
    img = Image.open(img_path).convert('RGB')
    img = img.resize(IMG_SIZE)
    img_array = np.array(img).astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_idx = np.argmax(predictions)
    confidence = predictions[0][predicted_idx] * 100

    print(f"\nImage: {img_path}")
    print(f"Disease: {class_names[predicted_idx]}")
    print(f"Confidence: {confidence:.2f}%")

    return class_names[predicted_idx], confidence


if __name__ == "__main__":
    # Yahan apni image ka path likho
    predict_image("data/raw/test/melanoma/img001.jpg")