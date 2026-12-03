"""Frozen standardized O4 Train targets, with independent file/content ownership."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from h96_data import read,require,sha
from popt_models import build_model
from runtime import write_json,canonical
from s_o4_assets import inputs

def content(array):
    return hashlib.sha256(array.tobytes()).hexdigest()

def identity(days,seed,anchor_sha,asset_binding,source):
    ids=np.asarray(days.history_train,dtype=np.int64)
    require(len(ids)==262 and np.all(days.dates[ids]<np.datetime64('2022-09-21')), 'teacher Train dates only')
    return dict(seed=seed, o4_checkpoint_sha256=anchor_sha,dates=days.dates[ids].astype(str).tolist(),
        asset_binding=asset_binding,teacher_source_sha256=source,shape=[262,96,3],dtype='float32',space='raw standardized',ids=ids.tolist())

def infer_teacher(days,features,anchor,ids):
    model=build_model('O4').eval()
    model.load_state_dict(anchor['state'],strict=True)
    model.requires_grad_(False)
    with torch.no_grad():
        return np.concatenate([model(*inputs(days,features,ids[j:j+16])).numpy() for j in range(0,len(ids),16)])

def cache(directory,days,features,seed,anchor,asset_binding,anchor_sha,create=False):
    source=sha(Path(__file__))
    meta=identity(days,seed,anchor_sha,asset_binding,source)
    ids=np.asarray(meta['ids'])
    data=directory/f'TEACHER_S{seed}.npy'
    record=data.with_suffix('.json')
    if not data.exists() and not record.exists() and create:
        value=infer_teacher(days,features,anchor,ids)
        with data.open('xb') as stream:
            np.save(stream,value,allow_pickle=False)
        write_json(record,dict(identity=meta,content_sha256=content(value),file_sha256=sha(data)))
    bound=read(record)
    value=np.load(data,allow_pickle=False)
    require(bound['identity']==meta and list(value.shape)==meta['shape'] and str(value.dtype)==meta['dtype']
         and np.isfinite(value).all() and bound['file_sha256']==sha(data)
         and bound['content_sha256']==content(value),'teacher cache identity')
    direct=infer_teacher(days,features,anchor,ids)
    require(np.array_equal(direct,value),'bitwise direct O4 teacher replay')
    lookup=np.full((len(days.dates),96,3),np.nan,dtype='float32')
    lookup[ids]=value
    return lookup,dict(file=data.name,manifest=record.name,sha256=sha(data),manifest_sha256=sha(record),
                       content_sha256=bound['content_sha256'],identity_sha256=canonical(meta))

