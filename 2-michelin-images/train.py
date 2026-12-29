"""Classify Michelin Guide photos as food or interior with a frozen InceptionV3.

Expects data/train and data/valid, each with one folder of images per class.
"""

from pathlib import Path

from tensorflow.keras import Model
from tensorflow.keras.applications.inception_v3 import InceptionV3
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATA = Path(__file__).with_name("data")
IMAGE_SIZE = (224, 224)
EPOCHS = 10


def build_model(classes: int) -> Model:
    """InceptionV3 as a fixed feature extractor, with one new trainable layer."""
    inception = InceptionV3(input_shape=(*IMAGE_SIZE, 3), weights="imagenet", include_top=False)
    inception.trainable = False
    output = Dense(classes, activation="sigmoid")(Flatten()(inception.output))
    model = Model(inception.input, output)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    augmented = ImageDataGenerator(
        rescale=1 / 255, shear_range=0.2, zoom_range=0.2, horizontal_flip=True
    )
    train = augmented.flow_from_directory(DATA / "train", target_size=IMAGE_SIZE)
    valid = ImageDataGenerator(rescale=1 / 255).flow_from_directory(
        DATA / "valid", target_size=IMAGE_SIZE
    )
    build_model(train.num_classes).fit(train, validation_data=valid, epochs=EPOCHS)


if __name__ == "__main__":
    main()
