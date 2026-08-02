from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from piisser_ml.bio import TAGS


class _ServingModule(tf.Module):
    def __init__(self, model: keras.Model) -> None:
        super().__init__()
        self.model = model

    @tf.function(
        input_signature=[tf.TensorSpec((None, 512), dtype=tf.int32, name="characters")],
        autograph=False,
    )
    def serve(self, characters: tf.Tensor) -> dict[str, tf.Tensor]:
        return {"logits": self.model(characters, training=False)}


def build_model() -> keras.Model:
    characters = keras.Input(shape=(512,), dtype="int32", name="characters")
    embedded = keras.layers.Embedding(
        input_dim=129,
        output_dim=24,
        mask_zero=True,
        name="character_embedding",
    )(characters)
    encoded = keras.layers.Bidirectional(
        keras.layers.LSTM(32, return_sequences=True),
        name="context",
    )(embedded)
    logits = keras.layers.Dense(len(TAGS), name="logits")(encoded)
    model = keras.Model(characters, logits)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    return model


def _export_saved_model(model: keras.Model, path: Path) -> None:
    serving_module = _ServingModule(model)
    tf.saved_model.save(
        serving_module,
        str(path),
        signatures={"serve": serving_module.serve},
    )
