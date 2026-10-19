# -*- coding: utf-8 -*-
"""scripts/*.cmd 定时任务包装器的字节检查（审查方 10-18 12:10，SO-20261018-01 补充三第 3 条；REVIEW_134）。

首版包装器经 bash printf 写出，"\\v" 之类的转义变成了 0x0B 等控制字符，schtasks 运行时包装器坏掉。
这里逐字节检查：不能有 0x20 以下的控制字符；换行只能是 LF 或 CRLF（单独的 CR 也算控制字符）。
"""
import glob
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMDS = sorted(glob.glob(os.path.join(ROOT, "scripts", "*.cmd")))


def bad_bytes(data):
    """控制字符的位置和值：0x20 以下、不是 LF、也不是 CRLF 里的 CR。"""
    out = []
    for i, c in enumerate(data):
        if c >= 0x20 or c == 0x0A:
            continue
        if c == 0x0D and i + 1 < len(data) and data[i + 1] == 0x0A:
            continue
        out.append((i, c))
    return out


def test_checker_itself():
    assert bad_bytes(b"@echo off\r\ncd /d C:\\x\npython a.py\r\n") == []
    assert bad_bytes(b"cd /d C:\x0bx\n") == [(8, 0x0B)]                 # "\v" 被 printf 转义成 0x0B
    assert bad_bytes(b"a\tb\n") == [(1, 0x09)]                         # 制表符也不行
    assert bad_bytes(b"a\rb") == [(1, 0x0D)] and bad_bytes(b"a\r") == [(1, 0x0D)]   # 单独的 CR
    assert bad_bytes(b"\x00\x1f") == [(0, 0x00), (1, 0x1F)]


def test_there_are_wrappers():
    assert CMDS, "scripts/ 下没有 .cmd 包装器（检查路径是否变了）"


@pytest.mark.parametrize("path", CMDS, ids=[os.path.basename(p) for p in CMDS])
def test_cmd_has_no_control_chars(path):
    with open(path, "rb") as fh:
        data = fh.read()
    bad = bad_bytes(data)
    assert not bad, f"{os.path.basename(path)} 含控制字符（字节位置, 值）：{[(i, hex(c)) for i, c in bad[:10]]}"
