import json,sys,importlib.util
from pathlib import Path
path=Path(__file__).with_name('check_delivery_support.py')
spec=importlib.util.spec_from_file_location('_r92_check_support',path);C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
def test_known_failed_acceptance_is_not_PASS(tmp_path):
 (tmp_path/'ACCEPTANCE.json').write_text(json.dumps(dict(compile_exit=0,normal=dict(exit_code=1),strict=dict(exit_code=0))))
 assert C.judge(tmp_path)['status']=='FAIL'
def test_missing_acceptance_NOT_READY_instead_of_FAIL(tmp_path):assert C.judge(tmp_path)['status']=='NOT_READY'
