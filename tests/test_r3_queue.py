# -*- coding: utf-8 -*-
"""R3（REVIEW_099 三）队列测试：
1. store.py parquet/_meta.json 原子写
2. factor_store_update 目标日期参数（非法格式拦截）
3. _PIPELINE_TIMEOUTS 与 JobSpec.timeout_s −60 对齐
4. gpt286b 输出标注「旧版对照」
5. plan 账本 metadata 携带前 2K 分数（在 test_plan_production 的真实 plan 上验证）
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vinf.ops import jobs as J


class TestAtomicWrites:
    def test_parquet_atomic_roundtrip(self, tmp_path):
        import pandas as pd
        from vinf.factors.store import _atomic_to_parquet
        df = pd.DataFrame({"date": ["20260104", "20260105"], "code": ["000001", "000002"]})
        p = str(tmp_path / "year=2026" / "data.parquet")
        _atomic_to_parquet(df, p)
        back = pd.read_parquet(p)
        assert list(back["code"]) == ["000001", "000002"]
        # 无残留临时文件
        assert [f for f in os.listdir(os.path.dirname(p)) if f.endswith(".tmp")] == []

    def test_json_atomic_roundtrip(self, tmp_path):
        from vinf.factors.store import _atomic_write_json
        p = str(tmp_path / "_meta.json")
        _atomic_write_json({"a": 1, "dates": ["20260104"]}, p)
        import json
        assert json.loads(Path(p).read_text(encoding="utf-8"))["a"] == 1
        assert not os.path.exists(p + ".tmp")
        # 覆写（os.replace 语义：目标被整体替换）
        _atomic_write_json({"a": 2, "dates": []}, p)
        assert json.loads(Path(p).read_text(encoding="utf-8"))["a"] == 2

    def test_write_points_use_atomic(self):
        """源码钉：store.py 里不得再出现非原子的 to_parquet(…)/_meta.json 直写。"""
        with open(os.path.join(os.path.dirname(os.path.dirname(J.__file__)),
                                "factors", "store.py"),
                   encoding="utf-8") as _fh:
            src = _fh.read()
        import re
        # 允许 _atomic_to_parquet 内部那一次 df.to_parquet(tmp, ...)
        direct = [ln for ln in src.splitlines()
                  if re.search(r"(?<!_)to_parquet\(", ln) and "tmp" not in ln]
        assert direct == [], f"非原子 to_parquet 直写: {direct}"
        assert '_atomic_write_json({' in src
        assert 'open(os.path.join(STORE2_DIR, "_meta.json"), "w"' not in src


class TestFsuTargetDate:
    def test_invalid_format_rejected(self, monkeypatch):
        monkeypatch.delenv("VINF_FSU_DATE", raising=False)
        for bad in ("2026-10-09", "20261009 ", "2026100", "abc", "202610099"):
            with pytest.raises(SystemExit, match="非法目标日期"):
                J.job_factor_store_update({}, target_date=bad)

    def test_env_override_validated(self, monkeypatch):
        monkeypatch.setenv("VINF_FSU_DATE", "2026/10/09")
        with pytest.raises(SystemExit, match="非法目标日期"):
            J.job_factor_store_update({})

    def test_argv_date_parsed(self, monkeypatch, tmp_path):
        """--date=YYYYMMDD 被读到；非法值在门禁之前拦截。"""
        monkeypatch.delenv("VINF_FSU_DATE", raising=False)
        old = sys.argv
        monkeypatch.setattr(sys, "argv", ["jobs.py", "--date=9999"])
        try:
            with pytest.raises(SystemExit, match="非法目标日期"):
                J.job_factor_store_update({})
        finally:
            pass


class TestPipelineTimeouts:
    def test_timeouts_map_aligns_spec_minus_60(self):
        for name, tmo in J._PIPELINE_TIMEOUTS.items():
            assert name in J.JOBS, f"{name} 不在 JOBS"
            assert J.JOBS[name].timeout_s - tmo == 60, \
                f"{name}: 子进程超时应=JobSpec({J.JOBS[name].timeout_s})−60，实为 {tmo}"

    def test_all_pipeline_names_covered(self):
        assert set(J._PIPELINE_TIMEOUTS) == set(J._PIPELINE_LOGS) == set(J._PIPELINE_SCRIPTS)


class TestGpt286bLabel:
    def test_registry_note_legacy(self):
        for n in ("factor_1705", "factor_2100"):
            assert "旧版对照" in J.JOBS[n].schedule.get("note", ""), \
                f"{n} schedule.note 未标旧版对照"

    def test_health_check_step_note_legacy(self):
        import inspect
        src = inspect.getsource(J.job_health_check)
        assert '_step(name, ok, note="旧版对照"' in src, \
            "health_check 的 factor_* 步骤未标旧版对照"
