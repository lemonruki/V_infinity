# -*- coding: utf-8 -*-
"""C1：scripts/export_registry.py 导出 FEATURE_REGISTRY.md，--check 核对是否过期。"""
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def ER():
    spec = importlib.util.spec_from_file_location(
        "export_registry", os.path.join(ROOT, "scripts", "export_registry.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_detects_missing_and_stale(ER, tmp_path):
    out = str(tmp_path / "FR.md")
    assert ER.main(["--out", out, "--check"]) == 1          # 不存在
    assert ER.main(["--out", out]) == 0
    assert ER.main(["--out", out, "--check"]) == 0          # 刚写完一致
    with open(out, "a", encoding="utf-8") as f:
        f.write("手改一行\n")
    assert ER.main(["--out", out, "--check"]) == 1          # 被手改 → 过期


def test_render_is_deterministic_and_lists_every_feature(ER):
    from vinf.alpha import registry as R
    a, b = ER.render(), ER.render()
    assert a == b
    for name in R.REGISTRY:
        assert f"| {name} |" in a


def test_committed_registry_file_up_to_date(ER):
    """仓库里的 FEATURE_REGISTRY.md 必须和登记表一致（改了特征要重跑导出脚本）。"""
    assert ER.main(["--check"]) == 0


def test_pipe_in_rationale_escaped(monkeypatch):
    from vinf.alpha import registry as R
    monkeypatch.setattr(R, "REGISTRY", {})
    R.register("pipe_demo", "price_volume", "a|b", ("chfq",), 1)(lambda b: b["chfq"])
    row = R.export_markdown().splitlines()[-1]
    assert "a\\|b" in row and row.count(" | ") == 6
