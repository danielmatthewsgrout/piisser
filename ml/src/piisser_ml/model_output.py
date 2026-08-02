from collections.abc import Mapping

import numpy as np
import tensorflow as tf

from piisser_ml.bio import TAGS
from piisser_ml.tokenization import SEQUENCE_LENGTH


def validate_probabilities(probabilities: np.ndarray) -> None:
    if probabilities.ndim not in (2, 3):
        raise ValueError("model probabilities have an invalid shape")
    if probabilities.shape[-1] != len(TAGS):
        raise ValueError("model probabilities have an invalid shape")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("model probabilities must be finite")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ValueError("model probabilities must be between 0 and 1")
    if not np.allclose(
        probabilities.sum(axis=-1),
        1.0,
        rtol=1e-5,
        atol=1e-6,
    ):
        raise ValueError("model probabilities must sum to 1")


def probabilities_from_outputs(outputs: object, batch_size: int) -> np.ndarray:
    if not isinstance(outputs, Mapping) or set(outputs) != {"logits"}:
        raise ValueError("model output must contain exactly logits")
    try:
        logits = np.asarray(outputs["logits"])
    except (TypeError, ValueError) as error:
        raise ValueError("model logits are malformed") from error
    if logits.shape != (batch_size, SEQUENCE_LENGTH, len(TAGS)):
        raise ValueError("model logits have an invalid shape")
    if logits.dtype != np.float32:
        raise ValueError("model logits must use float32")
    if not np.all(np.isfinite(logits)):
        raise ValueError("model logits must be finite")

    probabilities = tf.nn.softmax(logits, axis=-1).numpy()
    validate_probabilities(probabilities)
    return probabilities
