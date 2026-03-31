import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
import os

# Hyperparameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
DATASET_DIR = "dataset_frames"

if not os.path.exists(DATASET_DIR):
    print(f"Directory '{DATASET_DIR}' not found. Please run prepare_dataset.py first.")
    exit()

def build_edge_model(num_classes):
    # MobileNetV2 is lightweight and highly optimized for edge devices (Raspberry Pi, Jetson, mobile)
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Freeze base model layers initially
    base_model.trainable = False

    # Add custom head for our specific classification
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x) # Help prevent overfitting
    
    # Output layer
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    return model

def main():
    print("Loading data...")
    # Load training data
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    # Load validation data
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"Detected Classes for Tampering: {class_names}")

    # Build model
    print("Building MobileNetV2 edge-optimized model...")
    model = build_edge_model(num_classes)
    
    # Compile
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # Train
    print("Training model...")
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

    # Save model normal format
    model.save('camera_tampering_model.h5')
    print("Saved H5 model to camera_tampering_model.h5")

    # Edge optimization: Convert to TFLite 
    print("Optimizing model for edge devices (TFLite format)...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Optional: Apply optimizations for smaller file size and faster inference
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    tflite_model = converter.convert()

    with open('camera_tampering_model_edge.tflite', 'wb') as f:
        f.write(tflite_model)
    print("Edge device model successfully saved: camera_tampering_model_edge.tflite")

if __name__ == "__main__":
    main()
