"""Stage B degradation test (Phase 2 report, Section 5.5).

Runs the deployed realorai_modern detector on a balanced sample of 300 held-out
test images (150 AI, 150 real) after JPEG recompression, downscaling, blur and
noise, and writes docs/phase2_results/stageB_degradation.csv.
Paths below point to the evaluation machine's copies of the test images and the
prediction list (file, folder, label, part); change them for another machine.
"""
import sys, io, json, time, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/RealOrAI-CS455')
import torch; torch.set_num_threads(8)
from PIL import Image
from src.inference import Predictor
from src.transforms import perturb
from sklearn.metrics import roc_auc_score
d=pd.read_csv('/home/claude/p2/modern_preds.csv'); d=d[d.part=='test']
base={'aigen':'/home/claude/modern/aigen','webreal':'/home/claude/modern/webreal','testset':'/home/claude/baseline/testset','shots_folder':'/home/claude/modern/shots_folder'}
s=pd.concat([d[d.label==1].sample(150,random_state=0), d[d.label==0].sample(150,random_state=0)])
P=Predictor('/home/claude/allmodels')
levels={'jpeg':[100,90,75,60,50,30],'downscale':[1.0,0.75,0.5,0.25],'blur':[0.0,1.0,2.0,3.0],'noise':[0.0,0.02,0.05,0.1]}
imgs=[]
for r in s.itertuples():
    im=Image.open(f"{base[r.folder]}/{r.file}"); im.load(); imgs.append(im.convert('RGB'))
rows=[]; np.random.seed(0)
for kind,vals in levels.items():
    for v in vals:
        t=time.time(); ps=[]
        for im in imgs:
            x=perturb(im,kind,v)
            out=P.predict(x,'realorai_modern',provenance=False)
            ps.append(out['prob_ai'])
        ps=np.array(ps); y=s.label.values
        rows.append({'kind':kind,'level':v,'accuracy':float(((ps>=.5)==y).mean()),'roc_auc':float(roc_auc_score(y,ps)),
                     'ai_caught':float((ps[y==1]>=.5).mean()),'real_ok':float((ps[y==0]<.5).mean())})
        print(rows[-1], round(time.time()-t), flush=True)
        pd.DataFrame(rows).to_csv('/home/claude/p2/rob/modern_robustness.csv',index=False)
