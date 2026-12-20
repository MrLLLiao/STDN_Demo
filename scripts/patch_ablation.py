from pathlib import Path
p=Path('third_party/STDN/model.py'); s=p.read_text()
s=s.replace('import math\n','import math\nimport os\n')
s=s.replace('self.FC = FC(input_dims=[input_dim, D, D], units=[D, D, D], activations=[F.relu, F.relu, F.sigmoid],','self.ablation = os.getenv("STDN_ABLATION", "sin_relu_add")\n        final_activation = None if self.ablation == "no_sigmoid" else F.sigmoid\n        self.FC = FC(input_dims=[input_dim, D, D], units=[D, D, D], activations=[F.relu, F.relu, final_activation],')
s=s.replace('X = torch.sin(X)\n        His = X[:, :num_his]','if self.ablation not in ("no_sin", "sigmoid"):\n            X = torch.sin(X)\n        His = X[:, :num_his]')
s=s.replace('return His + F.relu(SE), Pred','if self.ablation == "raw_spatial_add":\n            return His + SE, Pred\n        return His + F.relu(SE), Pred')
p.write_text(s)
