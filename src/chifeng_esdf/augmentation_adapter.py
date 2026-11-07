"""Fixed-prefix augmented Train with timestamp-safe independent scenarios."""
import numpy as np
from data import digest
from identity import identity, read_json
from window_builder import synthetic_windows


def prefix(ids,multiplier):
    if len(ids)!=36 or len(set(ids))!=36 or multiplier not in (0,1,2,4):
        raise ValueError("Expected 36 unique scenario IDs and multiplier 0/1/2/4")
    return ids[:9*multiplier]


def load_generated(directory, length):
    manifest = directory/"samples.json"
    if read_json(directory/"samples.sha256.json")!=digest(manifest):
        raise ValueError("Generated manifest identity differs")
    meta = read_json(manifest)
    path = directory/"samples.npz"
    if (meta["identity"]!=identity() or meta["length"]!=length
            or digest(path)!=meta["samples_sha256"]):
        raise ValueError("Generated sample identity differs")
    if [row["order"] for row in meta["records"]] != list(range(36)):
        raise ValueError("Generated order mismatch")
    prefix([row["id"] for row in meta["records"]],4)
    with np.load(path,allow_pickle=False) as arrays:
        x,y = arrays["x_raw"],arrays["y_raw"]
        if len(x)!=36 or len(y)!=36:
            raise ValueError("Generated sample count mismatch")
        return meta, x, y, arrays["pc_trace"]



def verify_augmentation_arm(meta, seed, selection_sha256, freeze_sha256):
    if (meta["seed"]!=seed or meta["mode"]!="formal" or meta["strength"] not in (5,10)
            or meta["artifacts"]["selection_sha256"]!=selection_sha256
            or meta["artifacts"]["freeze_sha256"]!=freeze_sha256):
        raise ValueError("Expected guided generation from the approved selection and seed")
    return meta["variant"],meta["strength"]


def scenarios(meta,x,y,length,multiplier):
    ids = prefix([r["id"] for r in meta["records"]],multiplier)
    return [synthetic_windows(r["calendar_day"],w,p,length,r["id"])
            for r,w,p in zip(meta["records"][:len(ids)],x,y)]


class TrainingWindows:
    def __init__(self, real, synthetic, target):
        self.windows = [real,*synthetic]
        self.rows = [np.flatnonzero(w.target_valid[:,target]) for w in self.windows]
        self.boundaries = np.cumsum([0,*map(len,self.rows)])
        self.target = target

    def __len__(self):
        return int(self.boundaries[-1])

    def batch(self, ids, scaler):
        source = np.searchsorted(self.boundaries[1:],ids,side="right")
        x = np.empty((len(ids),self.windows[0].length,15),dtype="float32")
        y = np.empty(len(ids),dtype="float32")
        for group in np.unique(source):
            select = source==group
            w = self.windows[group]
            x[select],y[select] = w.batch(self.rows[group][ids[select]-self.boundaries[group]],scaler,self.target)
        return x,y,int((source>0).sum())

