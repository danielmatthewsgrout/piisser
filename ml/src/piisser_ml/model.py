import json
from pathlib import Path

import tensorflow as tf
from keras_hub.models import BertBackbone
from tensorflow import keras

from piisser_ml.bio import TAGS
from piisser_ml.tokenization import PRESET, SEQUENCE_LENGTH


class _ServingModule(tf.Module):
    def __init__(
        self,
        model: keras.Model,
        vocabulary_sha256: str,
        vocabulary_size: int,
    ) -> None:
        super().__init__()
        self.model = model
        self._artifact_metadata = json.dumps(
            {
                "vocabulary_sha256": vocabulary_sha256,
                "vocabulary_size": vocabulary_size,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @tf.function(input_signature=[], autograph=False)
    def artifact_metadata(self) -> tf.Tensor:
        return tf.constant(self._artifact_metadata)

    @tf.function(
        input_signature=[
            tf.TensorSpec(
                (None, SEQUENCE_LENGTH),
                dtype=tf.int32,
                name="token_ids",
            ),
            tf.TensorSpec(
                (None, SEQUENCE_LENGTH),
                dtype=tf.int32,
                name="segment_ids",
            ),
            tf.TensorSpec(
                (None, SEQUENCE_LENGTH),
                dtype=tf.int32,
                name="padding_mask",
            ),
        ],
        autograph=False,
    )
    def serve(
        self,
        token_ids: tf.Tensor,
        segment_ids: tf.Tensor,
        padding_mask: tf.Tensor,
    ) -> dict[str, tf.Tensor]:
        inputs = {
            "token_ids": token_ids,
            "segment_ids": segment_ids,
            "padding_mask": padding_mask,
        }
        return {"logits": self.model(inputs, training=False)}


def build_model(backbone: BertBackbone | None = None) -> keras.Model:
    if backbone is None:
        backbone = BertBackbone.from_preset(PRESET)
    backbone.trainable = True
    backbone.get_layer("pooled_dense").trainable = False

    inputs = {
        "token_ids": keras.Input(
            shape=(SEQUENCE_LENGTH,),
            dtype="int32",
            name="token_ids",
        ),
        "segment_ids": keras.Input(
            shape=(SEQUENCE_LENGTH,),
            dtype="int32",
            name="segment_ids",
        ),
        "padding_mask": keras.Input(
            shape=(SEQUENCE_LENGTH,),
            dtype="int32",
            name="padding_mask",
        ),
    }
    sequence_output = backbone(inputs)["sequence_output"]
    dropped = keras.layers.Dropout(0.1, name="token_dropout")(sequence_output)
    logits = keras.layers.Dense(len(TAGS), name="token_logits")(dropped)
    model = keras.Model(inputs=inputs, outputs=logits)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=2e-5),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        weighted_metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
        ],
        jit_compile=False,
    )
    return model


def _export_saved_model(
    model: keras.Model,
    path: Path,
    vocabulary_sha256: str,
    vocabulary_size: int,
) -> None:
    serving_module = _ServingModule(
        model,
        vocabulary_sha256,
        vocabulary_size,
    )
    tf.saved_model.save(
        serving_module,
        str(path),
        signatures={"serve": serving_module.serve},
    )
