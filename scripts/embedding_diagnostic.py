import torch, numpy as np, json, pathlib
import sys; sys.path.insert(0, "third_party/STDN"); from model import TEmbedding
# actual calendar slots from prepared PeMS04/07, compare current implementation and no-sin variant mathematically
out={}
for name in ['PEMS04','PEMS07']:
 p=pathlib.Path('artifacts/data/PeMS')/name/f'samples_12_12_5.npz'
 z=np.load(p)
 if 'trainTE' not in z.files: continue
 te=torch.from_numpy(z['trainTE'][:256]).long(); T=288; D=128
 torch.manual_seed(7); m=TEmbedding(295,D,1,0.1)
 with torch.no_grad():
  day=torch.nn.functional.one_hot(te[...,0]%7,7).float(); tod=torch.nn.functional.one_hot(te[...,1]%T,T).float(); h=m.FC(torch.cat((tod,day),-1).unsqueeze(2))
  sig=h.clone(); sin=torch.sin(h)
  def stats(x):
   return {'min':float(x.min()),'max':float(x.max()),'mean':float(x.mean()),'std':float(x.std()),'unique_time_vectors':int(torch.unique(x[:, :, 0, :].reshape(-1,D),dim=0).shape[0]),'adjacent_l2':float((x[:,1:,0,:]-x[:,:-1,0,:]).norm(dim=-1).mean())}
  out[name]={'before_sin_sigmoid':stats(sig),'after_sin':stats(sin),'sin_input_range':stats(h)}
print(json.dumps(out,indent=2))

