import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.utils import to_categorical, Sequence

# ═══════════════════════════════════════════
#              SETTINGS
# ═══════════════════════════════════════════
TRAIN_PATH = "data/raw/train"
TEST_PATH  = "data/raw/test"
IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
EPOCHS     = 20

# ═══════════════════════════════════════════
#   DATA GENERATOR — batch by batch load
# ═══════════════════════════════════════════
class SkinDataGenerator(Sequence):

    def __init__(self, file_paths, labels, num_classes, batch_size=32, shuffle=True):
        self.file_paths  = file_paths
        self.labels      = labels
        self.num_classes = num_classes
        self.batch_size  = batch_size
        self.shuffle     = shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.file_paths) / self.batch_size))

    def __getitem__(self, idx):
        batch_paths  = self.file_paths[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_labels = self.labels[idx * self.batch_size:(idx + 1) * self.batch_size]

        images = []
        for path in batch_paths:
            try:
                img = Image.open(path).convert('RGB')
                img = img.resize(IMG_SIZE)
                img = np.array(img).astype('float32') / 255.0
                images.append(img)
            except:
                images.append(np.zeros((224, 224, 3)))

        return np.array(images), to_categorical(batch_labels, self.num_classes)

    def on_epoch_end(self):
        if self.shuffle:
            combined = list(zip(self.file_paths, self.labels))
            np.random.shuffle(combined)
            self.file_paths, self.labels = zip(*combined)


# ═══════════════════════════════════════════
#   STEP 1 — FILE PATHS COLLECT KARO
# ═══════════════════════════════════════════
def collect_paths(data_path):
    file_paths  = []
    labels      = []
    class_names = sorted(os.listdir(data_path))

    print(f"Total diseases: {len(class_names)}\n")

    for label, class_name in enumerate(class_names):
        class_path = os.path.join(data_path, class_name)
        if not os.path.isdir(class_path):
            continue
        for img_file in os.listdir(class_path):
            img_path = os.path.join(class_path, img_file)
            file_paths.append(img_path)
            labels.append(label)
        print(f"  [{label}] {class_name} — {len(os.listdir(class_path))} images")

    print(f"\nTotal images: {len(file_paths)}")
    return file_paths, labels, class_names


# ═══════════════════════════════════════════
#   STEP 2 — MODEL BANAO
# ═══════════════════════════════════════════
def build_model(num_classes):
    print("\nLoading MobileNetV2...")
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.2)(x)
    output = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=output)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    print(f"Model ready! Classes: {num_classes}")
    return model


# ═══════════════════════════════════════════
#   STEP 3 — TRAIN KARO
# ═══════════════════════════════════════════
def train(model, train_gen, val_gen):
    os.makedirs("models/saved",       exist_ok=True)
    os.makedirs("models/checkpoints", exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            "models/checkpoints/best_model.h5",
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            patience=5,
            restore_best_weights=True,
            verbose=1
        )
    ]

    print("\nTraining started...\n")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    model.save("models/saved/skin_model.h5")
    print("\nModel saved: models/saved/skin_model.h5")
    return history


# ═══════════════════════════════════════════
#   STEP 4 — GRAPHS BANAO
# ═══════════════════════════════════════════
def plot_history(history):
    os.makedirs("reports/figures", exist_ok=True)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'],     label='Train')
    plt.plot(history.history['val_accuracy'], label='Validation')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'],     label='Train')
    plt.plot(history.history['val_loss'], label='Validation')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.legend()

    plt.tight_layout()
    plt.savefig('reports/figures/training_graphs.png')
    plt.show()
    print("Graphs saved!")


# ═══════════════════════════════════════════
#   STEP 5 — EVALUATE KARO
# ═══════════════════════════════════════════
def evaluate(model, class_names):
    print("\nLoading test data...")
    test_paths, test_labels, _ = collect_paths(TEST_PATH)

    print("Predicting...")
    all_preds = []
    for path in test_paths:
        try:
            img = Image.open(path).convert('RGB')
            img = img.resize(IMG_SIZE)
            img = np.array(img).astype('float32') / 255.0
            img = np.expand_dims(img, axis=0)
            pred = model.predict(img, verbose=0)
            all_preds.append(np.argmax(pred))
        except:
            all_preds.append(0)

    print("\nClassification Report:")
    print(classification_report(
        test_labels,
        all_preds,
        target_names=class_names
    ))

    cm = confusion_matrix(test_labels, all_preds)
    plt.figure(figsize=(20, 18))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=class_names,
                yticklabels=class_names,
                cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig('reports/figures/confusion_matrix.png')
    plt.show()
    print("Confusion matrix saved!")


# ═══════════════════════════════════════════
#              MAIN
# ═══════════════════════════════════════════
if __name__ == "__main__":

    print("="*50)
    print("  SKIN DISEASE DIAGNOSIS — ML PROJECT")
    print("="*50)

    # Step 1 — Paths collect karo
    print("\nSTEP 1: Collecting file paths...")
    file_paths, labels, class_names = collect_paths(TRAIN_PATH)
    NUM_CLASSES = len(class_names)

    # Class names save karo
    os.makedirs("models/saved", exist_ok=True)
    with open("models/saved/class_names.txt", "w") as f:
        for name in class_names:
            f.write(name + "\n")

    # Train / Val split
    from sklearn.model_selection import train_test_split
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        file_paths, labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )
    print(f"\nTrain: {len(train_paths)} | Val: {len(val_paths)}")

    # Generators banao
    train_gen = SkinDataGenerator(train_paths, train_labels, NUM_CLASSES, BATCH_SIZE)
    val_gen   = SkinDataGenerator(val_paths,   val_labels,   NUM_CLASSES, BATCH_SIZE, shuffle=False)

    # Step 2 — Model
    print("\nSTEP 2: Building model...")
    model = build_model(NUM_CLASSES)

    # Step 3 — Train
    print("\nSTEP 3: Training...")
    history = train(model, train_gen, val_gen)

    # Step 4 — Graphs
    print("\nSTEP 4: Plotting graphs...")
    plot_history(history)

    # Step 5 — Evaluate
    print("\nSTEP 5: Evaluating...")
    evaluate(model, class_names)

    print("\n" + "="*50)
    print("  PROJECT COMPLETE!")
    print("="*50)