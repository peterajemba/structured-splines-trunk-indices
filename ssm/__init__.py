"""Structured splines models (SSM): a clean-room Python rebuild.

Rebuilt from the text of P. O. Ajemba, "Structured Splines Models: Theory and
Application to the Clinical Management of Torso Deformities", PhD thesis,
University of Alberta, 2007. The original code was not available. Every place
where the thesis text was garbled or silent and a choice had to be made is
listed in SPEC.md as a numbered decision (D1, D2, ...), and the code refers to
those numbers.

Coordinate frame (D1): z is vertical (the equal-volume axis), x is lateral
(+x = the subject's right), y is anterior-posterior (+y = front).
"""

from .model import SSMConfig, build_model, StructuredSplinesModel, v2_config  # noqa: F401
from .indices import classify, CLASS_TABLE  # noqa: F401

__version__ = "0.2.0"
