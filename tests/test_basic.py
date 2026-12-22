"""Smoke tests: verify all public classes can be imported."""

from kingmaker.fitting import KingPSFFitter
from kingmaker.pdf import KingPDF, MarginalizedKingPDF, TemplateSmearedKingPDF
from kingmaker.wrapper import KingSpatialLikelihood


def test_imports():
    assert KingPDF is not None
    assert MarginalizedKingPDF is not None
    assert TemplateSmearedKingPDF is not None
    assert KingPSFFitter is not None
    assert KingSpatialLikelihood is not None
