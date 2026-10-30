import ast,os
from pathlib import Path
import pytest

def test_harness_allows_stdlib_and_null_but_rejects_credentials_and_external_writes(tmp_path):
 source=Path(__file__).parent/'g08_harness/case_worker.py'
 tree=ast.parse(source.read_text('utf-8'));functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('inside','audit')]
 ns=dict(Path=Path,os=os,OUTPUT=tmp_path/'isolated',HERE=tmp_path/'harness',VIOLATIONS=[])
 exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),ns)
 audit=ns['audit']
 audit('open',(str(tmp_path/'python/Lib/secrets.py'),'r',os.O_RDONLY))
 audit('open',(os.devnull,'w',os.O_WRONLY))
 assert not ns['VIOLATIONS']
 for event,args in [('open',(str(tmp_path/'secrets/api.json'),'r',os.O_RDONLY)),
                    ('open',(str(tmp_path/'external.txt'),'w',os.O_WRONLY)),
                    ('sqlite3.connect',('anything',)),('socket.connect',('anywhere',)),
                    ('subprocess.Popen',('anything',))]:
  with pytest.raises(PermissionError):audit(event,args)
 assert len(ns['VIOLATIONS'])==5
