import json
from pathlib import Path
p=Path('notebooks/STDN_PEMS04_multiseed_cloud.ipynb')
nb=json.loads(p.read_text(encoding='utf-8'))
for c in nb['cells']:
    if c.get('cell_type')!='code': continue
    s=''.join(c['source'])
    if 'import torch, numpy as np, pandas as pd' in s:
        s=s.replace("import torch, numpy as np, pandas as pd\nassert torch.cuda.is_available()", "import torch, numpy as np, pandas as pd\nos.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')\nassert torch.cuda.is_available()")
    if 'def make_run_script' in s:
        s=s.replace("'L':'2','K':'16','d':'8'", "'L':'1','K':'4','d':'4'")
        s=s.replace("'batch_size':'64'", "'batch_size':'8'")
        s=s.replace("'epochs':'50'", "'epochs':'30'")
        s=s.replace("'patience':'10'", "'patience':'8'")
    if 'rows=[]' in s and 'for dataset in DATASETS' in s:
        s=s.replace("if result.returncode or not hit: raise RuntimeError(f'失败或无法解析: {log}')", "if result.returncode or not hit:\n        rows.append({'dataset':dataset,'variant':variant,'seed':seed,'error':text[-4000:],'log':str(log)})\n        pd.DataFrame(rows).to_csv(ART/'raw_results.csv',index=False)\n        continue")
        s=s.replace("result=subprocess.run([sys.executable,'-u',str(run/'train.py'),'--config',str(cp)],cwd=run,env=env,text=True,stdout=log.open('w'),stderr=subprocess.STDOUT)", "env['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'\n      result=subprocess.run([sys.executable,'-u',str(run/'train.py'),'--config',str(cp)],cwd=run,env=env,text=True,stdout=log.open('w'),stderr=subprocess.STDOUT)")
        s=s.replace("summary=raw.groupby(['dataset','variant'])[['mae','rmse','mape']].agg(['mean','std']).reset_index()", "valid=raw.dropna(subset=['mae','rmse','mape'])\nsummary=valid.groupby(['dataset','variant'])[['mae','rmse','mape']].agg(['mean','std']).reset_index()")
    c['source']=s.splitlines(True)
p.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
# syntax check
for i,c in enumerate(nb['cells']):
    if c.get('cell_type')=='code': compile(''.join(c['source']),f'cell{i}','exec')
print('PASS',len(nb['cells']))
