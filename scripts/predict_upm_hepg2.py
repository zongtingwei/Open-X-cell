"""Predict the 258 UPM HepG2 perturbations with the Replogle-Nadig checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import torch

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def predict(args,config):
    from open_x_cell.training import load_checkpoint
    from open_x_cell.priors import PriorStore
    from open_x_cell.inference import _aligned_gene_indices,_diffuse
    root=args.release; b=root/'benchmark'
    assert sha(root/'checkpoint.pt')==config['checkpoint_sha256']
    a=ad.read_h5ad(args.controls or b/'inference_controls.h5ad')
    assert a.obs_names.tolist()==config['control_obs_names']
    sets=np.load(b/'control_sets.npy');assert sets.shape==(8,32)
    model,cfg,vocab=load_checkpoint(root/'checkpoint.pt',map_location=args.device)
    store=PriorStore.from_files({s:b/f'priors/{s}.npz' for s in config['prior_sha256']},cfg)
    x=a.X.toarray() if hasattr(a.X,'toarray') else np.asarray(a.X)
    args.predictions.mkdir(parents=True,exist_ok=True)
    micro=args.microbatch
    for i,target in enumerate(config['targets']):
        if args.target and target!=args.target:continue
        path=args.predictions/f'{target}.npz'
        if path.exists():raise FileExistsError(path)
        ii,mi,names,pid=_aligned_gene_indices(a,vocab,cfg,target,None)
        prior=store.batch_for_perturbations([target],cfg)
        cells=[]
        for j,rows in enumerate(sets):
            values=np.asarray(x[rows][:,ii],dtype=np.float32)
            while True:
                try:
                    chunks=[_diffuse(model,cfg,values[k:k+micro],torch.tensor(mi[None]),
                         torch.tensor([pid]),prior,i*8+j,torch.device(args.device),'bfloat16',
                         return_mode='cumulative_scattered') for k in range(0,32,micro)]
                    break
                except torch.OutOfMemoryError:
                    if micro==1:raise
                    micro//=2;torch.cuda.empty_cache()
            cells.append(np.concatenate(chunks))
        pred=np.concatenate(cells)
        np.savez_compressed(path,cells=pred,genes=np.asarray(names),target=target,
            controls=np.asarray(a.obs_names[sets.reshape(-1)].tolist()),
            checkpoint_sha256=config['checkpoint_sha256'],seeds=np.arange(i*8,i*8+8),
            cell_microbatch=micro,output_space='log1p(CP10K)')
        print('PREDICTED',i,target,pred.shape,flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--target", help="Run one target; otherwise run all 258 targets.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--microbatch", type=int, default=32)
    args = parser.parse_args()
    if args.microbatch < 1:
        parser.error("--microbatch must be positive")
    config = json.loads((args.release / "benchmark/config.json").read_text())
    if args.target is not None and args.target not in config["targets"]:
        parser.error("--target is not in the released HepG2 test split")
    predict(args, config)
