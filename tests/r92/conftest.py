"""Synthetic-only PR tests: no live database/registry/ledger/network operations."""
import sqlite3,sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
@pytest.fixture(autouse=True)
def isolated_io(monkeypatch,tmp_path):
    monkeypatch.setenv('VINF_NOTIFY','off')
    monkeypatch.setenv('VINF_OPS_ROOT',str(tmp_path/'ops'))
    monkeypatch.setenv('VINF_LEDGER_ROOT',str(tmp_path/'accounts'))
    import socket
    monkeypatch.setattr(socket.socket,'connect',lambda *a,**k:(_ for _ in ()).throw(AssertionError('network_forbidden_in_PR_tests')))
    real=sqlite3.connect
    def memory_only(path,*a,**kw):
        if str(path)!=':memory:':raise AssertionError('live_database_forbidden:'+str(path))
        return real(path,*a,**kw)
    monkeypatch.setattr(sqlite3,'connect',memory_only)
    from vinf.research import protocol as P
    folder=tmp_path/'registry';folder.mkdir()
    for name,file in [('UNSEAL_REGISTRY','unseal_registry.json'),('UNSEAL_LOG_P','unseal_log.jsonl'),('EXPERIMENTS_P','experiments.jsonl')]:monkeypatch.setattr(P,name,str(folder/file))
    monkeypatch.setattr(P,'RESEARCH_DIR',str(folder))
    if hasattr(P,'REGISTRY_CHAIN_P'):monkeypatch.setattr(P,'REGISTRY_CHAIN_P',str(folder/'registry_changes.jsonl'))
