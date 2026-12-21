import json
from pathlib import Path
p=Path('notebooks/STDN_PEMS04_multiseed_cloud.ipynb')
cells=[]
def md(s): cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
def code(s): compile(s,'<cell>','exec'); cells.append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':s.splitlines(True)})
md('''# STDN PeMS04 / PeMS07 双 T4 DDP 多随机种子消融实验\n\n使用 `torchrun --nproc_per_node=2`，每个进程绑定自己的 `LOCAL_RANK`，模型先 DDP 包装再创建优化器，训练数据按 rank 分片。结果持续写入 CSV，Kernel 重启后可继续补跑。''')
code('''from pathlib import Path\nimport configparser, os, re, shutil, subprocess, sys\nROOT=Path.cwd()\ncandidates=[Path('/kaggle/working/STDN_Demo'),Path('/kaggle/input/STDN_Demo'),ROOT]\nrepo=Path('/kaggle/working/STDN_Demo')\nrepo_url=os.environ.get('STDN_GITHUB_REPO','https://github.com/MrLLLiao/STDN_Demo.git')\nrepo_branch=os.environ.get('STDN_GITHUB_BRANCH','master')\nif (repo/'.git').exists():\n    subprocess.run(['git','-C',str(repo),'fetch','--depth','1','origin',repo_branch],check=True)\n    subprocess.run(['git','-C',str(repo),'reset','--hard',f'origin/{repo_branch}'],check=True)\n    subprocess.run(['git','-C',str(repo),'submodule','sync','--recursive'],check=True)\n    subprocess.run(['git','-C',str(repo),'submodule','update','--init','--recursive','--depth','1'],check=True)\nelse:\n    clone=subprocess.run(['git','clone','--depth','1','--recurse-submodules','--shallow-submodules','--branch',repo_branch,repo_url,str(repo)],text=True)\n    if clone.returncode != 0: raise RuntimeError('GitHub clone 失败，请检查 Kaggle 网络或仓库地址。')\nif (repo/'third_party/STDN/train.py').exists(): candidates.insert(0,repo)\nfor p in candidates:\n    if (p/'third_party/STDN/train.py').exists(): ROOT=p; break\nelse: raise FileNotFoundError('请先把主仓库作为 Kaggle Dataset 挂载到 /kaggle/input/STDN_Demo，或上传仓库压缩包后解压到 /kaggle/working/STDN_Demo')\nos.chdir(ROOT)\nprint('Git repository:', ROOT)\nsubprocess.run(['git','remote','-v'],check=False)\nsubprocess.run(['git','status','--short'],check=False)\nART=ROOT/'artifacts/kaggle_multiseed'; DATA=ROOT/'artifacts/data/PeMS'; ART.mkdir(parents=True,exist_ok=True); DATA.mkdir(parents=True,exist_ok=True)\nos.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')\n''')
code('''import importlib.util, torch\nmissing=[x for x in ('torch_geometric','fastdtw') if importlib.util.find_spec(x) is None]\nif missing: subprocess.check_call([sys.executable,'-m','pip','install','-q',*missing])\nimport numpy as np, pandas as pd\nassert torch.cuda.is_available() and torch.cuda.device_count()>=2, f'需要双 GPU，当前 {torch.cuda.device_count()}'\nprint([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])\nsubprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total,utilization.gpu,memory.used','--format=csv,noheader'],check=False)\n''')
code('''import urllib.request\nfor f in ('PEMS04.npz','PEMS04.csv','PEMS07.npz','PEMS07.csv'):\n    if not (DATA/f).exists(): urllib.request.urlretrieve(f'https://zenodo.org/api/records/7816008/files/{f}/content',DATA/f)\nfor name,nodes,start in [('PEMS04',307,1514764800),('PEMS07',883,1493596800)]:\n    d=DATA/name; d.mkdir(exist_ok=True); out=d/f'{name}_stdn.npz'\n    if not out.exists():\n        raw=np.load(DATA/f'{name}.npz')['data']; flow=raw[...,:1].astype('float64'); ts=start+np.arange(len(flow),dtype=np.int64)*300\n        np.savez_compressed(out,data=np.concatenate([flow,np.broadcast_to(ts[:,None,None],(len(flow),nodes,1))],axis=-1))\n    sample=d/'samples_12_12_5.npz'\n    if not sample.exists():\n        c=configparser.ConfigParser(); c['Data']={'num_of_vertices':str(nodes),'time_slice_size':'5','train_ratio':'0.6','val_ratio':'0.2','test_ratio':'0.2','data_file':str(out),'output_dir':str(d)}; c['Training']={'num_his':'12','num_pred':'12'}; cp=ART/f'{name}_prepare.conf'\n        with cp.open('w') as h:c.write(h)\n        subprocess.run([sys.executable,'-B','third_party/STDN/prepareData.py','--config',str(cp)],check=True)\n''')
code("SEEDS=[1,2,3]; VARIANTS=['sin_relu_add','sigmoid','no_sin','no_sigmoid','raw_spatial_add']; DATASETS=['PEMS04','PEMS07']\n")
code(r'''def make_run(dataset,variant,seed):
    run=ART/f'{dataset}_{variant}_seed{seed}'; run.mkdir(parents=True,exist_ok=True); src=ROOT/'third_party/STDN'
    for f in ('model.py','train.py','utils.py','graph_utils.py','metrics.py'): shutil.copy2(src/f,run/f)
    mp=run/'model.py'; m=mp.read_text(encoding='utf-8', errors='replace')
    m=m.replace('device = torch.device("cuda:{}".format(0) if torch.cuda.is_available() else "cpu")','device = torch.device("cuda:" + os.environ.get("LOCAL_RANK","0") if torch.cuda.is_available() else "cpu")')
    m=m.replace('import math\n','import math\nimport os\n',1).replace('ind = torch.tensor(ind,dtype=torch.long)','ind = torch.as_tensor(ind,dtype=torch.long,device=device)')
    m=m.replace('self.FC = FC(input_dims=[input_dim, D, D], units=[D, D, D], activations=[F.relu, F.relu, F.sigmoid],','self.ablation=os.getenv("STDN_ABLATION","sin_relu_add")\n        final_activation=None if self.ablation=="no_sigmoid" else F.sigmoid\n        self.FC = FC(input_dims=[input_dim,D,D], units=[D,D,D], activations=[F.relu,F.relu,final_activation],')
    m=m.replace('X = torch.sin(X)\n        His = X[:, :num_his]','if self.ablation not in ("no_sin","sigmoid"):\n            X=torch.sin(X)\n        His=X[:, :num_his]').replace('return His + F.relu(SE), Pred','if self.ablation=="raw_spatial_add": return His+SE, Pred\n        return His+F.relu(SE), Pred'); mp.write_text(m)
    tp=run/'train.py'; t=tp.read_text(encoding='utf-8', errors='replace'); t=t.replace('from model import first_model, make_model','from model import first_model, make_model\nimport torch.distributed as dist\nfrom torch.nn.parallel import DistributedDataParallel as DDP\nRANK=int(os.getenv("RANK","0")); LOCAL_RANK=int(os.getenv("LOCAL_RANK","0")); WORLD_SIZE=int(os.getenv("WORLD_SIZE","1")); DDP_ENABLED=WORLD_SIZE>1\nif DDP_ENABLED:\n    torch.cuda.set_device(LOCAL_RANK); dist.init_process_group("nccl")')
    t=t.replace('torch.cuda.set_device(ctx)\n        device = torch.device("cuda")','ctx=LOCAL_RANK if DDP_ENABLED else ctx\n        torch.cuda.set_device(ctx); device=torch.device("cuda",ctx)')
    t=t.replace('model = model.to(device)\n','model=model.to(device)\nif DDP_ENABLED: model=DDP(model,device_ids=[LOCAL_RANK],output_device=LOCAL_RANK,find_unused_parameters=False)\nmodel_for_state=model.module if DDP_ENABLED else model\n',1)
    t=t.replace('best_model = deepcopy(model.state_dict())','best_model = deepcopy(model_for_state.state_dict())').replace('model.load_state_dict(best_model)','model_for_state.load_state_dict(best_model)')
    t=t.replace('num_train = trainX.shape[0]','if DDP_ENABLED: trainX,trainTE,trainY=(a[RANK::WORLD_SIZE] for a in (trainX,trainTE,trainY))\nnum_train=trainX.shape[0]')
    t=t.replace("print('test       %.2f\\t%.2f\\t%.2f\\t%.2f%%' %","if RANK==0: print('test       %.2f\\t%.2f\\t%.2f\\t%.2f%%' %")
    t=t.replace('torch.manual_seed(int(os.getenv(\'STDN_SEED\',\'0\')))','seed=int(os.getenv(\'STDN_SEED\',\'0\'))+RANK\n torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)')
    tp.write_text(t)
    nodes=307 if dataset=='PEMS04' else 883; c=configparser.ConfigParser(); c['Data']={'graph_signal_matrix_filename':str(DATA/dataset/'samples_12_12_5.npz'),'distance_csv_path':str(DATA/f'{dataset}.csv'),'dataset_name':dataset,'num_of_vertices':str(nodes),'time_slice_size':'5'}; c['Training']={'gpu':'1','ctx':'0','L':'1','K':'8','d':'8','mode':'train','batch_size':'64','epochs':'30','learning_rate':'0.001','patience':'8','decay_epoch':'10','num_his':'12','num_pred':'12','in_channels':'1','out_channels':'1','T_miss_len':'12','node_miss_rate':'0.1','self_weight_dis':'0.05','reference':'3','order':'2'}; cp=run/'config.conf'
    with cp.open('w') as h:c.write(h)
    return run,cp
''')
code(r'''def metrics(text):
    x=re.search(r'(?m)^test\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)%?',text)
    return None if not x else {'mae':float(x.group(2)),'rmse':float(x.group(3)),'mape':float(x.group(4))}
rows=[]; csv=ART/'raw_results.csv'
if csv.exists(): rows=pd.read_csv(csv).to_dict('records')
done={(r['dataset'],r['variant'],int(r['seed'])) for r in rows if pd.notna(r.get('mae'))}
for dataset in DATASETS:
  for variant in VARIANTS:
    for seed in SEEDS:
      key=(dataset,variant,seed)
      if key in done: continue
      run,cp=make_run(dataset,variant,seed); log=run/'train.log'; env=os.environ.copy(); env.update(STDN_ABLATION=variant,STDN_SEED=str(seed),PYTHONUNBUFFERED='1')
      with log.open('w') as h: result=subprocess.run(['torchrun','--standalone','--nproc_per_node=2',str(run/'train.py'),'--config',str(cp)],cwd=run,env=env,text=True,stdout=h,stderr=subprocess.STDOUT)
      text=log.read_text(errors='replace'); rec={'dataset':dataset,'variant':variant,'seed':seed,'log':str(log),'returncode':result.returncode}; rec.update(metrics(text) or {'error':text[-6000:]}); rows=[r for r in rows if (r.get('dataset'),r.get('variant'),int(r.get('seed')))!=key]+[rec]; pd.DataFrame(rows).to_csv(csv,index=False)
raw=pd.DataFrame(rows); valid=raw.dropna(subset=['mae','rmse','mape'])
if not valid.empty:
  summary=valid.groupby(['dataset','variant'])[['mae','rmse','mape']].agg(['mean','std']).reset_index(); summary.columns=['_'.join(str(x) for x in c if x).rstrip('_') for c in summary.columns]; summary.to_csv(ART/'summary_mean_std.csv',index=False); display(summary)
print('成功:',len(valid),'失败:',len(raw)-len(valid))
''')
md('''输出文件为 `raw_results.csv`、`summary_mean_std.csv` 和每个运行目录的 `train.log`。重新运行会跳过已成功配置并补跑失败配置。''')
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
p.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print('wrote',p,len(cells))






