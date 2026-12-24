"""Figures computed from actual experiment outputs only."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def save_figure(fig, path):
    fig.tight_layout()
    for ext in (".png",".pdf"):
        fig.savefig(str(path)+ext,dpi=300,bbox_inches="tight")
    plt.close(fig)

def plot_tuning(tables, path):
    fig,ax=plt.subplots(figsize=(8,4.7))
    width=.75/len(tables)
    for i,(name,grid,winner) in enumerate(tables):
        best=(grid.sort_values(["reported_OA_percent","OA_val_std","tau"],ascending=[False,True,True])
              .drop_duplicates("k").sort_values("k"))
        bars=ax.bar(np.arange(len(best))+(i-(len(tables)-1)/2)*width,
                    100*best.OA_val_mean,width,yerr=100*best.OA_val_std,capsize=3,label=name)
        for bar,(_,r) in zip(bars,best.iterrows()):
            if (r.k,r.tau)==winner:
                bar.set_edgecolor("black"); bar.set_linewidth(2)
            ax.annotate(f"τ={r.tau:g}",(bar.get_x()+bar.get_width()/2,100*(r.OA_val_mean+r.OA_val_std)),
                        ha="center",va="bottom",fontsize=7)
    ax.set_xticks(np.arange(len(best)),best.k.astype(int))
    ax.set(xlabel="Number of selected neighbors k",ylabel="Validation OA (%)"); ax.legend()
    save_figure(fig,path)

def plot_stability(histories,out):
    hist=pd.DataFrame(histories)
    hist["gap"]=100*(hist.train_OA-hist.val_OA)
    for number, labels in [(8,["Hard / Fixed","Annealed"]),(9,["Hard / Fixed","Soft"])]:
        fig,axs=plt.subplots(2,2,figsize=(10,7))
        for ax,label in zip(axs[0],labels):
            h=hist[hist.variant==label].groupby("epoch").mean(numeric_only=True)
            ax.plot(h.index,100*h.train_OA,label="Train")
            ax.plot(h.index,100*h.val_OA,label="Validation")
            ax.set(title=label,ylabel="OA (%)"); ax.legend()
            axs[1,0].plot(h.index,h.gap,label=label)
            axs[1,1].plot(h.index,h.loss_sup,label=f"{label}: Train")
            axs[1,1].plot(h.index,h.val_loss,"--",label=f"{label}: Validation")
        axs[1,0].set(title="Generalization gap",ylabel="Gap (pp)")
        axs[1,1].set(title="Training and validation loss",ylabel="Loss")
        for ax in axs.flat:
            ax.set_xlabel("Epoch"); ax.grid(alpha=.2); ax.legend(fontsize=7)
        save_figure(fig,out/f"Figure{number}")
