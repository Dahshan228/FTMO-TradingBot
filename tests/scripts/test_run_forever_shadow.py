from __future__ import annotations


def test_supervisor_module_importable():
    from scripts import run_forever_shadow
    assert hasattr(run_forever_shadow, "main")


def test_shadow_main_module_importable():
    from src.broker import shadow_main
    assert hasattr(shadow_main, "main")
