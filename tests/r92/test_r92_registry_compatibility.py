import copy,importlib.util,json,os,sys,types,uuid
from pathlib import Path
from unittest.mock import patch
import pytest
from vinf.research import protocol as P
HERE=Path(__file__).resolve().parent
ROOT=Path(__file__).resolve().parents[2]
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def seed(entries):
    path=Path(P.UNSEAL_REGISTRY);path.write_text(json.dumps(dict(entries=entries,meta='preserve')),encoding='utf-8');return path
def entry(**kwargs):return dict(dict(id='TARGET',study='synthetic',purpose='holdout_2425',status='open',max_uses=2,used=0),**kwargs)
def test_six_missing_APIs_are_present_and_known_old_failure_is_detected():
    old=module(HERE/'g08_harness/before/vinf/research/protocol.py','_r92_before_readonly')
    names=('registry_for_file','read_chain','verify_chain','commit_registry','chain_path','_file_sha256')
    assert all(not hasattr(old,n) for n in names)
    assert all(callable(getattr(P,n)) for n in names)
@pytest.mark.parametrize('amount',[-1,-2,True,'2',2.5,None])
def test_holdout_unlimited_and_invalid_quota_rejected_without_writing(amount):
    p=seed([entry(max_uses=amount)]);before=p.read_bytes()
    with pytest.raises(P.ResearchSealedError):P.check_holdout_access('synthetic')
    assert p.read_bytes()==before and not Path(P.UNSEAL_LOG_P).exists()
def test_exact_ID_updates_open_target_not_first_closed_match():
    old=entry(id='CLOSED',status='closed',used=2);unrelated=entry(id='OTHER',study='different');target=entry()
    path=seed([old,target,unrelated]);P.check_holdout_access('synthetic');after=json.loads(path.read_text('utf-8'))
    assert after['entries']==[old,dict(target,used=1),unrelated] and after['meta']=='preserve'
    assert len(Path(P.UNSEAL_LOG_P).read_text('utf-8').splitlines())==1
    assert P.verify_chain(P.read_chain())==[]
def test_duplicate_open_or_ID_fails_closed():
    for rows in ([entry(),entry(id='SECOND')],[entry(),entry(study='other')]):
        p=seed(rows);before=p.read_bytes()
        with pytest.raises(P.ResearchSealedError):P.check_holdout_access('synthetic')
        assert p.read_bytes()==before
def test_registry_tool_and_audit_import_this_same_protocol(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    audit=module(ROOT/'scripts/registry_audit.py','_r92_audit');monkeypatch.setitem(sys.modules,'registry_audit',audit)
    tool=module(ROOT/'scripts/registry_tool.py','_r92_registry_tool')
    assert tool.P is P
    seed([]);value=tool.verify();assert not value['problems']
    tool.add(id='NEW',study='other',purpose='forward_execution',max_uses=-1,approved_by='synthetic fixture')
    assert len(P.read_chain())==1 and not tool.verify()['problems']
def test_C5_explicitly_rejects_cached_foreign_module(tmp_path,monkeypatch):
    c5=module(ROOT/'scripts/accept_c5_walkforward.py','_r92_c5')
    foreign=types.ModuleType('foreign');foreign.__file__=str(tmp_path/'elsewhere.py')
    monkeypatch.setattr(c5.importlib,'import_module',lambda name:foreign)
    with pytest.raises(RuntimeError,match='C5_mixed_repository_import'):c5.import_identity()
def test_B_table_and_D01_D02_exact_candidate_sources(tmp_path,monkeypatch):
    harness=HERE/'g08_harness'
    for rel in ('vinf/research/protocol.py','scripts/registry_tool.py','scripts/registry_audit.py','scripts/accept_c5_walkforward.py'):
        assert (ROOT/rel).read_bytes()==(harness/'candidate'/rel).read_bytes()
    run=module(harness/'run_dryrun.py','_r92_isolated_B_table')
    mode='strict' if os.environ.get('R92_TEST_MODE')=='strict' else 'normal'
    root=harness/'runs'/('pr_'+mode+'_'+uuid.uuid4().hex);root.mkdir(parents=True)
    monkeypatch.setitem(sys.modules,'window_policy',types.SimpleNamespace(remaining=lambda now:3600.))
    run.PYTHON=Path(sys.executable)
    records=run.observe(mode,root)
    failures=[dict(case=r['case'],why=r['candidate_failures']) for r in records if not r['passed']]
    assert not failures,failures
    assert len(records)==len(run.CASES)
