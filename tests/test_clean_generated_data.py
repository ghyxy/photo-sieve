from __future__ import annotations

from clean_generated_data import ROOT, safe_to_delete


def test_clean_generated_data_safety_boundaries():
    assert safe_to_delete((ROOT / "runs" / "example").resolve())
    assert not safe_to_delete(ROOT.resolve())
    assert not safe_to_delete((ROOT / ".model_cache").resolve())
