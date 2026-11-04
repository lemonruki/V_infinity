from pathlib import Path
import importlib,json,os

def test_all_changed_runtime_imports_are_exact_local_PR_candidates():
 root=Path(__file__).resolve().parents[2];records=[]
 for name in ('vinf.bt.auction','vinf.bt.auction_io','vinf.bt.auction_thresholds',
              'vinf.bt.engine2','vinf.bt.executor','vinf.bt.frozen','vinf.bt.planfill',
              'vinf.ops.jobs','vinf.ops.prod_reliability','vinf.research.protocol'):
  m=importlib.import_module(name);source=Path(m.__file__).resolve()
  assert source==(root/(name.replace('.','/')+'.py')).resolve(),(name,str(source))
  records.append(dict(module=name,file=str(source)))
 target=os.environ.get('R92_IMPORT_IDENTITY_OUT')
 if target:
  with Path(target).open('x',encoding='utf-8') as f:json.dump(records,f,ensure_ascii=False,indent=2)
