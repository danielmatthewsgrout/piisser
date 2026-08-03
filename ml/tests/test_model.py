import json
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from keras_hub.models import BertBackbone

from piisser_ml.bio import TAGS
from piisser_ml.model import _export_saved_model, build_model
from piisser_ml.training import _configure_determinism

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*unexpected keyword argument.*:DeprecationWarning"
)


def tiny_backbone() -> BertBackbone:
    return BertBackbone(
        vocabulary_size=32,
        num_layers=1,
        num_heads=2,
        hidden_dim=8,
        intermediate_dim=16,
        dropout=0.1,
        max_sequence_length=128,
        name="tiny_bert_backbone",
    )


def tiny_inputs(batch_size: int = 2) -> dict[str, np.ndarray]:
    token_ids = np.zeros((batch_size, 128), dtype=np.int32)
    token_ids[:, :4] = ((2, 5, 6, 3),)
    padding_mask = np.zeros_like(token_ids)
    padding_mask[:, :4] = 1
    return {
        "token_ids": token_ids,
        "segment_ids": np.zeros_like(token_ids),
        "padding_mask": padding_mask,
    }


def test_model_has_three_bert_inputs_and_token_logits() -> None:
    backbone = tiny_backbone()

    model = build_model(backbone=backbone)

    assert {tensor.name for tensor in model.inputs} == {
        "token_ids",
        "segment_ids",
        "padding_mask",
    }
    assert all(tensor.shape == (None, 128) for tensor in model.inputs)
    assert model.output_shape == (None, 128, len(TAGS))
    assert model.get_layer("tiny_bert_backbone") is backbone
    assert model.get_layer("token_dropout").rate == 0.1
    assert model.get_layer("token_logits").units == len(TAGS)


def test_model_keeps_encoder_trainable_and_freezes_unused_pooler() -> None:
    backbone = tiny_backbone()

    model = build_model(backbone=backbone)

    assert backbone.trainable is True
    assert backbone.get_layer("pooled_dense").trainable is False
    assert any(
        "transformer_layer_0" in variable.path for variable in model.trainable_weights
    )
    assert not any(
        "pooled_dense" in variable.path for variable in model.trainable_weights
    )


def test_model_compiles_with_production_optimizer_loss_and_weighted_accuracy() -> None:
    model = build_model(backbone=tiny_backbone())
    compile_config = model.get_compile_config()

    assert float(
        tf.keras.backend.get_value(model.optimizer.learning_rate)
    ) == pytest.approx(2e-5)
    assert isinstance(model.loss, tf.keras.losses.SparseCategoricalCrossentropy)
    assert model.loss.from_logits is True
    weighted_metrics = compile_config["weighted_metrics"]
    assert len(weighted_metrics) == 1
    assert weighted_metrics[0]["config"]["name"] == "accuracy"


def test_model_trains_on_a_tiny_in_memory_batch() -> None:
    inputs = tiny_inputs()
    labels = np.zeros((2, 128), dtype=np.int32)
    labels[:, 1:3] = ((1, 2),)
    sample_weights = np.zeros((2, 128), dtype=np.float32)
    sample_weights[:, 1:3] = 1.0
    model = build_model(backbone=tiny_backbone())

    history = model.fit(
        inputs,
        labels,
        sample_weight=sample_weights,
        batch_size=2,
        epochs=1,
        verbose=0,
    )

    assert np.isfinite(history.history["loss"][0])
    assert np.isfinite(history.history["accuracy"][0])
    assert model(inputs, training=False).shape == (2, 128, len(TAGS))


def test_seed_configuration_reproduces_initial_weights() -> None:
    _configure_determinism(1234)
    first_weights = build_model(backbone=tiny_backbone()).get_weights()
    _configure_determinism(1234)
    second_weights = build_model(backbone=tiny_backbone()).get_weights()

    assert len(first_weights) == len(second_weights)
    for first, second in zip(first_weights, second_weights, strict=True):
        np.testing.assert_array_equal(first, second)


def test_saved_model_has_named_serve_signature(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    vocabulary_sha256 = "a" * 64

    _export_saved_model(
        build_model(backbone=tiny_backbone()),
        model_dir,
        vocabulary_sha256,
        32,
    )

    saved_model = tf.saved_model.load(model_dir)
    assert json.loads(saved_model.artifact_metadata().numpy()) == {
        "vocabulary_sha256": vocabulary_sha256,
        "vocabulary_size": 32,
    }
    assert set(saved_model.signatures) == {"serve"}
    signature = saved_model.signatures["serve"]
    positional, keyword = signature.structured_input_signature
    assert positional == ()
    assert set(keyword) == {"token_ids", "segment_ids", "padding_mask"}
    assert all(
        tensor.shape == tf.TensorShape((None, 128)) and tensor.dtype == tf.int32
        for tensor in keyword.values()
    )
    assert set(signature.structured_outputs) == {"logits"}
    assert signature.structured_outputs["logits"].shape == tf.TensorShape(
        (None, 128, len(TAGS))
    )
    inputs = tiny_inputs()
    outputs = signature(
        token_ids=tf.constant(inputs["token_ids"]),
        segment_ids=tf.constant(inputs["segment_ids"]),
        padding_mask=tf.constant(inputs["padding_mask"]),
    )
    assert outputs["logits"].shape == (2, 128, len(TAGS))
    assert outputs["logits"].dtype == tf.float32
