import os
import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)

def load_dataset(data_path):
    images = []
    labels = []
    class_names = sorted(os.listdir(data_path))

    print(f"Total diseases found: {len(class_names)}")
    print(f"Diseases: {class_names}\n")

    for label, class_name in enumerate(class_names):
        class_path = os.path.join(data_path, class_name)

        if not os.path.isdir(class_path):
            continue

        print(f"Loading [{label}] {class_name}...")

        for img_file in os.listdir(class_path):
            img_path = os.path.join(class_path, img_file)
            try:
                img = Image.open(img_path).convert('RGB')
                img = img.resize(IMG_SIZE)
                images.append(np.array(img))
                labels.append(label)
            except Exception as e:
                print(f"  Error: {img_file} — {e}")

    images = np.array(images)
    labels = np.array(labels)

    print(f"\nTotal images loaded: {len(images)}")
    print(f"Total classes: {len(class_names)}")

    return images, labels, class_names


if __name__ == "__main__":
    images, labels, class_names = load_dataset("data/raw/train")
    print(f"Images shape: {images.shape}")