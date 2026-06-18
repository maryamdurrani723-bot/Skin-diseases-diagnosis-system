import os
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

def build_model(num_classes):

    # ── 1. MobileNetV2 base model ──
    print("Loading MobileNetV2...")
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False

    # ── 2. Apni layers add karo ──
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.2)(x)
    output = Dense(num_classes, activation='softmax')(x)

    # ── 3. Model compile karo ──
    model = Model(inputs=base_model.input, outputs=output)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    print(f"Model ready! Total classes: {num_classes}")
    return model


def train_model(model, X_train, X_val, y_train, y_val):

    # ── Folders banao ──
    os.makedirs("models/saved",       exist_ok=True)
    os.makedirs("models/checkpoints", exist_ok=True)

    # ── Callbacks ──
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

    # ── Training ──
    print("\nTraining started...\n")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=32,
        callbacks=callbacks
    )

    # ── Model save karo ──
    model.save("models/saved/skin_model.h5")
    print("\nModel saved: models/saved/skin_model.h5")

    return history


if __name__ == "__main__":
    print("train_model.py ready!")