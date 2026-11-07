"""Cache normalized timelines, gathering only the current effective batch."""
import numpy as np
import torch


class DeviceWindows:
    def __init__(self, windows, rows, scaler, target, device):
        offsets = np.cumsum([0,*[len(w.features) for w in windows[:-1]]])
        self.slots = np.concatenate([w.index[r]+offset for w,r,offset in zip(windows,rows,offsets)])
        self.features = torch.from_numpy(np.concatenate([scaler.features(w.features) for w in windows])).to(device)
        self.targets = torch.from_numpy(np.concatenate([scaler.targets(w.power,target) for w in windows])).to(device)
        self.history = torch.arange(-windows[0].length,0,device=device)
        self.slot_tensor = torch.from_numpy(self.slots).to(device)
        self.real_count = len(rows[0])

    def batch(self, indices):
        slots = self.slot_tensor[indices]
        return self.features[slots[:,None]+self.history],self.targets[slots]

    def validation_batch(self, start, stop):
        return self.batch(slice(start,stop))[0]
