"""Run manuscript experiments excluding the depth study and external SOTA methods."""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import gc
import time
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from config import DATASETS, SPLIT_FOLDERS, TOPK_CANDIDATES, TAU_CANDIDATES, SECTIONS
from data_loader import load_dataset, load_split
from graph import build_spatial_graph
from sampler import build_neighbor_slots, local_topk_mask
from train import train_gcn, train_gcn_dynamic_sampling
from utils import set_seed, compute_all_metrics
from figures import save_figure, plot_tuning, plot_stability

@dataclass(frozen=True)
class Job:
    k: int
    tau: float
    method: str = "DAN_S"
    window: int = 5
    depth: int = 3
    backbone: str = "GCN"
    corr_mode: str = "signed"
    anneal: bool = False
    hard: bool = True

def without_coefficients(row):
    # Do not export learned coefficient values. The sampler checkpoint remains usable.
    return {key:value for key,value in row.items()
            if key.lower() not in ("alpha","beta","log_alpha","log_beta")}

def write_table(rows, out):
    out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame([without_coefficients(row) for row in rows])
    df.to_csv(out/"per_run.csv",index=False)
    keys=[c for c in ("dataset","variant","method","window","k","tau","depth","backbone","corr_mode","anneal","hard") if c in df]
    vals=[c for c in ("OA_val","OA_test","AA_test","Kappa_test","preproc_time",
                      "train_time","infer_time","total_time","peak_mem_MB","params_M","params_sampler_M","params_total_M",
                      "flops_G","flops_inference_G","selected_edges") if c in df]
    ag=df.groupby(keys,dropna=False,sort=False)[vals].agg(["mean",lambda x:x.std(ddof=0)])
    ag.columns=[f"{a}_{'mean' if b=='mean' else 'std'}" for a,b in ag.columns]
    ag.reset_index().to_csv(out/"summary.csv",index=False)

class DatasetExperiment:
    def __init__(self,name,args):
        self.name=name; self.args=args; self.folder=SPLIT_FOLDERS[name]
        t=time.perf_counter()
        self.H,self.W,self.gt,self.X,self.y,self.nc,self.valid,self.pix=load_dataset(name,args.data_dir)
        self.data_time=time.perf_counter()-t
        self.splits={s:load_split(name,s,args.splits_dir,self.pix,self.y,
                                  allow_flat=len(args.datasets)==1) for s in args.seeds}
        self.graphs={}; self.cache={}
        cfg=DATASETS[name]; self.paper=Job(cfg["top_k"],cfg["tau"])
        metadata=args.output_dir/self.folder
        metadata.mkdir(parents=True,exist_ok=True)
        pd.DataFrame([dict(seed=s,path=v["path"],split_seed=v["split_seed"],sha256=v["sha256"],
                           train=len(v["ids"][0]),validation=len(v["ids"][1]),test=len(v["ids"][2]))
                      for s,v in self.splits.items()]).to_csv(metadata/"split_manifest.csv",index=False)
        self.base=self.paper

    def graph(self,w):
        if w not in self.graphs:
            t=time.perf_counter()
            edge,_=build_spatial_graph(self.valid,self.H,self.W,w)
            self.graphs[w]=(edge,self.data_time+time.perf_counter()-t)
        return self.graphs[w]

    def fit(self,job,seed):
        key=(job,seed)
        if key in self.cache:
            return self.cache[key]
        graph,prep=self.graph(job.window)
        ids,masks=self.splits[seed]["ids"],self.splits[seed]["masks"]
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        set_seed(seed)
        if job.method in ("Full_24_neighbor","Random_topk") and job.backbone=="GCN":
            g=graph
            if job.method=="Random_topk":
                device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
                g=graph.to(device)
                layout=build_neighbor_slots(g,len(self.y),job.window**2-1)
                generator=torch.Generator(device=device).manual_seed(seed)
                scores=torch.rand(g.size(1),device=device,generator=generator)
                g=g[:,local_topk_mask(scores,layout,job.k)]
            # Keep identical initial weights for the same seed across controls.
            set_seed(seed)
            r=train_gcn(self.X,self.y,g,*masks,self.nc,depth=job.depth,
                        num_epochs=self.args.epochs,evaluate_test=False)
            del g
        else:
            r=train_gcn_dynamic_sampling(self.X,self.y,graph,*masks,self.nc,
                 num_epochs=self.args.epochs,top_k=job.k,tau=job.tau,method=job.method,
                 seed=seed,depth=job.depth,backbone=job.backbone,corr_mode=job.corr_mode,
                 anneal=job.anneal,hard=job.hard,evaluate_test=False)
        # No test metrics are accessed during fitting or the hyperparameter sweep.
        row={k:(v.item() if isinstance(v,np.generic) else v) for k,v in r.items() if isinstance(v,(float,int,np.number))}
        row.update(asdict(job),dataset=self.folder,seed=seed,split_seed=self.splits[seed]["split_seed"],
                   preproc_time=prep,total_time=prep+r["train_time"]+r["infer_time"])
        row["params_total_M"]=row.get("params_M",0.)+row.get("params_sampler_M",0.)
        row["flops_inference_G"]=(len(self.y)*self.X.shape[1]*128+len(self.y)*128*self.nc+
            job.depth*(2*len(self.y)*128*128+2*r["selected_edges"]*128))/1e9 if job.backbone=="GCN" else np.nan
        # The analytic FLOP formula is GCN-specific.
        if job.backbone!="GCN": row["flops_G"]=np.nan
        if job.method in ("Full_24_neighbor","Random_topk"):
            row.update(params_sampler_M=0.)
        cached=dict(row=without_coefficients(row),pred=r["pred_all"].detach().cpu().numpy().copy(),
                    history=[without_coefficients(h) for h in r.get("history",[])],
                    model_state_dict={k:v.detach().cpu().clone() for k,v in r["model"].state_dict().items()})
        sampler=r.get("sampler")
        if sampler is not None and job.method not in ("Full_24_neighbor","Random_topk"):
            cached["sampler_state_dict"]={k:v.detach().cpu().clone() for k,v in sampler.state_dict().items()}
        del r,sampler
        self.cache[key]=cached
        return cached

    def evaluate(self,job,seed,label,test=True):
        r=self.fit(job,seed)
        row=dict(without_coefficients(r["row"]),variant=label)
        if test:
            ids=self.splits[seed]["ids"][2]
            pc,oa,aa,kappa=compute_all_metrics(self.y[ids],r["pred"][ids],self.nc)
            row.update(OA_test=float(oa),AA_test=float(aa),Kappa_test=float(kappa))
            return row,r,pc
        return row,r,None

    def section_dir(self,sec):
        p=self.args.output_dir/sec/self.folder
        p.mkdir(parents=True,exist_ok=True)
        return p

    def tuning(self):
        out=self.section_dir("4.3.2"); rows=[]
        for k in TOPK_CANDIDATES:
            for tau in TAU_CANDIDATES:
                for seed in self.args.seeds:
                    row,_,_=self.evaluate(Job(k,tau),seed,f"k={k}, tau={tau}",test=False)
                    rows.append(row)
                    write_table(rows,out)
        df=pd.DataFrame(rows)
        grid=df.groupby(["k","tau"]).OA_val.agg(OA_val_mean="mean",OA_val_std=lambda x:x.std(ddof=0)).reset_index()
        # At manuscript reporting precision, tie -> smaller validation std -> smaller k.
        grid["reported_OA_percent"]=(100*grid.OA_val_mean).round(2)
        grid=grid.sort_values(["reported_OA_percent","OA_val_std","k","tau"],ascending=[False,True,True,True])
        grid.to_csv(out/"validation_ranking.csv",index=False)
        winner=(int(grid.iloc[0].k),float(grid.iloc[0].tau))
        plot_tuning([(self.folder,grid,winner)],out/"Figure5")
        if self.args.select_from_validation:
            self.base=Job(*winner)
        return self.folder,grid,winner

    def main_results(self):
        out=self.section_dir("4.2"); rows=[]; classes=[]
        plt.imsave(out/"ground_truth.png",self.gt.reshape(self.H,self.W),cmap="nipy_spectral",vmin=0,vmax=self.nc)
        for seed in self.args.seeds:
            row,r,pc=self.evaluate(self.base,seed,"DAN-S")
            rows.append(row); classes.extend(dict(seed=seed,Class=c+1,accuracy=v) for c,v in enumerate(pc))
            pred=r["pred"]; idx=self.splits[seed]["ids"][2]
            np.save(out/f"DAN_S_seed{seed}_predictions.npy",pred)
            cm=confusion_matrix(self.y[idx],pred[idx],labels=np.arange(self.nc))
            pd.DataFrame(cm,index=np.arange(1,self.nc+1),columns=np.arange(1,self.nc+1)).to_csv(out/f"DAN_S_seed{seed}_confusion_matrix.csv")
            image=np.zeros(self.H*self.W,dtype=int); image[self.pix]=pred+1
            plt.imsave(out/f"DAN_S_seed{seed}.png",image.reshape(self.H,self.W),cmap="nipy_spectral",vmin=0,vmax=self.nc)
            torch.save(dict(model_state_dict=r["model_state_dict"],sampler_state_dict=r["sampler_state_dict"],
                       config=dict(asdict(self.base),dataset=self.folder,seed=seed,epochs=self.args.epochs,
                                   input_dim=self.X.shape[1],n_classes=self.nc),
                       split_sha256=self.splits[seed]["sha256"],metrics=row),out/f"model_seed{seed}.pth")
            pd.DataFrame([without_coefficients(h) for h in r["history"]]).to_csv(out/f"history_seed{seed}.csv",index=False)
            write_table(rows,out)
            pcdf=pd.DataFrame(classes)
            pcdf.to_csv(out/"per_class_accuracy_per_run.csv",index=False)
            pcdf.groupby("Class").accuracy.agg(mean="mean",std=lambda x:x.std(ddof=0)).to_csv(out/"per_class_accuracy.csv")
        fig,axs=plt.subplots(1,2,figsize=(8,4))
        for ax,file,title in zip(axs,["ground_truth.png",f"DAN_S_seed{self.args.seeds[0]}.png"],["Ground truth","DAN-S"]):
            ax.imshow(plt.imread(out/file)); ax.set_title(title); ax.axis("off")
        save_figure(fig,out/f"Figure{dict(ip=2,pu=3,sa=4)[self.name]}_DAN_S_only")

    def jobs_for(self,sec):
        b=self.base
        if sec=="4.3.1":
            return [(f"{w}x{w}",replace(b,window=w,k=min(b.k,w*w-1))) for w in (3,5,7)]
        if sec=="4.3.3":
            return [("Entropy alone",replace(b,method="Entropy_alone")),
                    ("Correlation alone (signed)",replace(b,method="Correlation_alone",corr_mode="signed")),
                    ("Entropy + signed Pearson",replace(b,corr_mode="signed")),
                    ("Entropy + absolute Pearson",replace(b,corr_mode="abs")),
                    ("Entropy + squared Pearson",replace(b,corr_mode="square"))]
        if sec=="4.3.4":
            return [(label,replace(b,method=m,k=24 if m=="Full_24_neighbor" else b.k)) for label,m in [
                ("Full 24-neighbor","Full_24_neighbor"),("Random top-k","Random_topk"),
                ("Fixed-score deterministic","Fixed_score_deterministic"),("Fixed-score stochastic","Fixed_score_stochastic"),
                ("Learned-score deterministic","Learned_score_deterministic"),("DAN-S","DAN_S")]]
        if sec=="4.3.5":
            return [(f"{backbone} {label}",replace(b,backbone=backbone,method=m,k=24 if m=="Full_24_neighbor" else b.k))
                    for backbone in ("GCN","GraphSAGE","GAT") for label,m in [("without DAN-S","Full_24_neighbor"),("+ DAN-S","DAN_S")]]
        if sec=="4.4.1":
            return [("DAN-S",b)]
        if sec=="4.4.3":
            return [("Hard / Fixed",b),("Annealed",replace(b,anneal=True)),("Soft",replace(b,hard=False))]
        raise ValueError(sec)

    def ablation(self,sec):
        if sec=="4.3.5" and self.name!="sa": return
        if sec=="4.4.1" and self.name!="ip": return
        out=self.section_dir(sec); rows=[]; histories=[]
        for label,job in self.jobs_for(sec):
            for seed in self.args.seeds:
                row,r,_=self.evaluate(job,seed,label,test=sec!="4.4.3")
                if sec=="4.4.3":
                    histories.extend(dict(without_coefficients(h),variant=label,seed=seed) for h in r["history"])
                rows.append(row); write_table(rows,out)
        if sec=="4.3.3":
            # A compact Table 6-style export, including all three test metrics.
            df=pd.read_csv(out/"summary.csv")
            columns=["dataset","variant","k","tau"]
            table=df[columns].copy()
            for metric,label in [("OA_test","OA"),("AA_test","AA"),("Kappa_test","Kappa")]:
                table[f"{label}_mean_percent"]=100*df[f"{metric}_mean"]
                table[f"{label}_std_percent"]=100*df[f"{metric}_std"]
            table.to_csv(out/"Table6_entropy_correlation.csv",index=False)
        if sec=="4.4.3":
            pd.DataFrame(histories).to_csv(out/"curves.csv",index=False)
            plot_stability(histories,out)

def run_all(args):
    tuning_tables=[]
    for name in args.datasets:
        exp=DatasetExperiment(name,args)
        # Keep the manuscript order even if --sections was supplied out of order.
        # With fresh validation-based hyperparameters, tuning must precede evaluation.
        if args.select_from_validation and "4.3.2" in args.sections:
            tuning_tables.append(exp.tuning())
        for sec in SECTIONS:
            if sec not in args.sections:
                continue
            if sec=="4.2":
                exp.main_results()
            elif sec=="4.3.2":
                if not args.select_from_validation:
                    tuning_tables.append(exp.tuning())
            else:
                exp.ablation(sec)
        del exp; gc.collect()
    if len(tuning_tables)>1:
        plot_tuning(tuning_tables,args.output_dir/"4.3.2"/"Figure5")
