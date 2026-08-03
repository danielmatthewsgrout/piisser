from piisser_ml.domain import ENTITY_SUBTYPES

TAGS = ("O",) + tuple(
    f"{prefix}-{sub_type.upper()}"
    for sub_type in ENTITY_SUBTYPES
    for prefix in ("B", "I")
)
TAG_TO_ID = {tag: index for index, tag in enumerate(TAGS)}
