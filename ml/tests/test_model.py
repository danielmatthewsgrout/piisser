from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from piisser_ml.bio import TAGS
from piisser_ml.domain import Example, LabeledSpan
from piisser_ml.model import _export_saved_model, build_model
from piisser_ml.synthetic import training_arrays
from piisser_ml.training import _configure_determinism

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*unexpected keyword argument.*:DeprecationWarning"
)


def test_model_has_expected_shapes_and_layers() -> None:
    model = build_model()

    assert model.input_shape == (None, 512)
    assert model.output_shape == (None, 512, 5)
    embedding = model.get_layer("character_embedding")
    assert embedding.input_dim == 129
    assert embedding.output_dim == 24
    assert embedding.mask_zero is True
    assert model.get_layer("context").forward_layer.units == 32


def test_model_honours_padding_sample_weights() -> None:
    examples = (
        Example("Ada", (LabeledSpan("person", 0, 3),)),
        Example("No details.", ()),
    )
    characters, labels, sample_weights = training_arrays(examples)
    changed_padding_labels = labels.copy()
    changed_padding_labels[sample_weights == 0.0] = len(TAGS) - 1
    model = build_model()
    logits = model(characters, training=False)

    original_loss = model.compute_loss(
        x=characters,
        y=labels,
        y_pred=logits,
        sample_weight=sample_weights,
    )
    changed_loss = model.compute_loss(
        x=characters,
        y=changed_padding_labels,
        y_pred=logits,
        sample_weight=sample_weights,
    )

    np.testing.assert_allclose(original_loss.numpy(), changed_loss.numpy())


def test_model_trains_on_a_tiny_in_memory_batch() -> None:
    examples = (
        Example("Ada", (LabeledSpan("person", 0, 3),)),
        Example("At 12 Main.", (LabeledSpan("address", 3, 10),)),
    )
    characters, labels, sample_weights = training_arrays(examples)
    model = build_model()

    history = model.fit(
        characters,
        labels,
        sample_weight=sample_weights,
        batch_size=2,
        epochs=1,
        verbose=0,
    )

    assert np.isfinite(history.history["loss"][0])
    assert model(characters, training=False).shape == (2, 512, 5)


def test_seed_configuration_reproduces_initial_weights() -> None:
    _configure_determinism(1234)
    first_weights = build_model().get_weights()
    _configure_determinism(1234)
    second_weights = build_model().get_weights()

    assert len(first_weights) == len(second_weights)
    for first, second in zip(first_weights, second_weights, strict=True):
        np.testing.assert_array_equal(first, second)


def test_saved_model_has_named_serve_signature(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"

    _export_saved_model(build_model(), model_dir)

    saved_model = tf.saved_model.load(model_dir)
    assert set(saved_model.signatures) == {"serve"}
    signature = saved_model.signatures["serve"]
    positional, keyword = signature.structured_input_signature
    assert positional == ()
    assert set(keyword) == {"characters"}
    assert keyword["characters"].shape == tf.TensorShape((None, 512))
    assert keyword["characters"].dtype == tf.int32
    assert set(signature.structured_outputs) == {"logits"}
    assert signature.structured_outputs["logits"].shape == tf.TensorShape(
        (None, 512, 5)
    )
