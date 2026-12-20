import numpy as np, pathlib, configparser
for name,nodes in [('PEMS04',307),('PEMS07',883)]:
 src=pathlib.Path('artifacts/data/PeMS')/name/'samples_12_12_5.npz'; out=pathlib.Path('artifacts/data/PeMS')/name/'ablation_samples.npz'; z=np.load(src)
 kw={}
 for split in ['train','val','test']:
  n=256 if split=='train' else 128
  kw[split+'_x']=z[split+'_x'][:n]; kw[split+'_target']=z[split+'_target'][:n]; kw[split+'TE']=z[split+'TE'][:n]
 np.savez(out,**kw)
 c=configparser.ConfigParser(); c['Data']={'graph_signal_matrix_filename':str(out),'distance_csv_path':str(pathlib.Path('artifacts/data/PeMS')/(name+'.csv')),'dataset_name':name,'num_of_vertices':str(nodes),'time_slice_size':'5'}; c['Training']={'gpu':'1','ctx':'0','L':'1','K':'4','d':'4','mode':'train','batch_size':'32','epochs':'2','learning_rate':'0.001','patience':'2','decay_epoch':'2','num_his':'12','num_pred':'12','in_channels':'1','out_channels':'1','T_miss_len':'12','node_miss_rate':'0.1','self_weight_dis':'0.05','reference':'3','order':'2'}
 with open('configs/'+name+'_ablation.conf','w') as f:c.write(f)
