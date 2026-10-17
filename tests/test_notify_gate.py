# -*- coding: utf-8 -*-
"""REVIEW_092 §2.9 / §10 第 1 条：邮件闸门与固定说明测试。

- 白名单合并后 weekly_report 必须能通过闸门（旧版 _wl 少了它，周六周报
  永远发不出去）——用 mock SMTP 端到端验证；
- 固定说明不得再含"统计显著"，必须如实写 G2 样本外不通过。
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import vinf.ops.notify as N


class TestGateWhitelist:
    def test_weekly_report_passes_gate_mock_smtp(self, monkeypatch, tmp_path):
        """weekly_report 在 prod 环境（无 PYTEST 标记）下能走到 SMTP 发送。"""
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        monkeypatch.setenv("VINF_NOTIFY", "prod")
        monkeypatch.setattr(N, "ALERTS_FILE", str(tmp_path / "ALERTS.md"))
        monkeypatch.setattr(N, "_smtp_config",
                            lambda: {"host": "h", "port": 465,
                                     "user": "u", "password": "p",
                                     "from": "u@x", "to": "me@x"})
        sent = []

        class FakeSrv:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def login(self, u, p):
                pass

            def send_message(self, m):
                sent.append(m["Subject"])

        class FakeSMTP:
            def __init__(self, *a, **kw):
                pass

        monkeypatch.setattr(N.smtplib, "SMTP_SSL", FakeSMTP)
        # FakeSrv 是 SMTP_SSL(...) with 的实例 → 让构造直接返回 FakeSrv
        monkeypatch.setattr(N.smtplib, "SMTP_SSL",
                            lambda *a, **kw: FakeSrv())
        ok, err = N._send_email_real("周报", "body", "一般",
                                     sender="weekly_report")
        assert ok is True, f"weekly_report 被闸门拦截: {err}"
        assert sent and "周报" in sent[0]

    def test_unknown_sender_blocked(self, monkeypatch, tmp_path):
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        monkeypatch.setenv("VINF_NOTIFY", "prod")
        monkeypatch.setattr(N, "ALERTS_FILE", str(tmp_path / "ALERTS.md"))
        ok, err = N._send_email_real("x", "y", sender="random_entry")
        assert ok is False and "gate_blocked" in err

    def test_env_off_blocked(self, monkeypatch, tmp_path):
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        monkeypatch.setenv("VINF_NOTIFY", "off")
        monkeypatch.setattr(N, "ALERTS_FILE", str(tmp_path / "ALERTS.md"))
        ok, err = N._send_email_real("x", "y", sender="weekly_report")
        assert ok is False and "gate_blocked" in err

    def test_single_whitelist_source(self):
        """白名单只有一份：_send_email 里不再有第二份漂移清单。"""
        with open(os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "vinf", "ops", "notify.py"),
            encoding="utf-8") as _fh:
            src = _fh.read()
        assert "_wl" not in src, "_send_email 内仍有第二份白名单 _wl"
        for s in N._EMAIL_SENDERS:
            assert isinstance(s, str)
        assert "weekly_report" in N._EMAIL_SENDERS


class TestDisclaimer:
    def test_no_significance_claim(self):
        """G2 不通过后的固定说明：无"统计显著"，如实写样本外未通过。"""
        d = N.FIXED_DISCLAIMER
        assert "统计显著" not in d
        assert "模拟账户" in d and "不自动下单" in d
        assert "2016–2019" in d or "2016-2019" in d
        assert "没有通过" in d
        assert "未经证实" in d
        assert "前推验证" in d

    def test_no_stale_hardcoded_lines(self):
        """早报/晚报不再写死"周日上线"。"""
        with open(os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "vinf", "ops", "notify.py"),
            encoding="utf-8") as _fh:
            src = _fh.read()
        assert "模拟账户周日上线" not in src
