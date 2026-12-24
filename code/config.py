"""Experimental settings from the December 7 manuscript."""

TAU_S = 0.5
NUM_EPOCHS = 200
SEEDS = (42,43,44,45,46)
TOPK_CANDIDATES = (7,13,15,21)
TAU_CANDIDATES = (.3,.5)
SECTIONS = ("4.2","4.3.1","4.3.2","4.3.3","4.3.4","4.3.5","4.4.1","4.4.3")
SPLIT_FOLDERS = {"ip":"IP","pu":"PU","sa":"Salinas"}
DATASETS = {
    "ip": {
        "data": "Indian_pines_corrected.mat", "gt": "Indian_pines_gt.mat",
        "data_key": "indian_pines_corrected", "gt_key": "indian_pines_gt",
        "H": 145, "W": 145,
        "top_k": 21, "tau": 0.5,
    },
    "pu": {
        "data": "PaviaU.mat", "gt": "PaviaU_gt.mat",
        "data_key": "paviaU", "gt_key": "paviaU_gt",
        "H": 610, "W": 340,
        "top_k": 15, "tau": 0.5,
    },
    "sa": {
        "data": "Salinas_corrected.mat", "gt": "Salinas_gt.mat",
        "data_key": "salinas_corrected", "gt_key": "salinas_gt",
        "H": 512, "W": 217,
        "top_k": 13, "tau": 0.3,
    },
}
