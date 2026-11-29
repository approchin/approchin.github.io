"""Verify only the registered 4,608 edited words in the two staged checkpoints."""
import hashlib,json,os,struct
from pathlib import Path
import numpy as np

runtime=Path('/content/lingbot_v1_wsp')
base=runtime/'model/model.safetensors'
stage=runtime/'failure_atlas/bell_l4_bilateral/pilot/weights'
proposed=stage/'checkpoint/model.safetensors'
receipt=stage/'candidate_receipt.json'
assert hashlib.sha256(receipt.read_bytes()).hexdigest()=='47e1c5ae5e47b229923312c9efab03d27954394e28ff68c7a8def107c45d038c'
identity=json.loads(receipt.read_bytes())
assert identity['base_sha256']=='12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752'
assert identity['edited_sha256']=='3486b93bac37a735ed809cd3632202a7318a48ff54166b11d1eaae0c6a6bbd5b'
delta=stage/'candidate_delta.npz'
assert hashlib.sha256(delta.read_bytes()).hexdigest()==identity['patch_sha256']
assert base.stat().st_mode & 0o222 == 0

def header(path):
    with path.open('rb') as f:
        size,=struct.unpack('<Q',f.read(8))
        assert 0<size<16*1024*1024
        return 8+size,json.loads(f.read(size))

def words(path,offsets):
    fd=os.open(path,os.O_RDONLY)
    try:
        return np.asarray([struct.unpack('<I',os.pread(fd,4,int(offset)))[0] for offset in offsets],dtype=np.uint32)
    finally:
        os.close(fd)

start,base_header=header(base)
changed_start,changed_header=header(proposed)
assert start==changed_start
prefix='model.qwenvl_with_expert.qwen_expert.model.layers.35.mlp.'
manifest={}
for name in ('down_proj.weight','gate_proj.weight','up_proj.weight'):
    full=prefix+name
    assert base_header[full]==changed_header[full]
    shape=base_header[full]['shape']
    assert base_header[full]['dtype']=='F32'
    assert shape==([768,2752] if name.startswith('down_') else [2752,768])
    manifest[full]={**base_header[full],'absolute_start':start+base_header[full]['data_offsets'][0]}

with np.load(delta,allow_pickle=False) as patch:
    offsets=patch['offsets']
    assert len(offsets)==4608 and len(set(map(int,offsets)))==4608
    assert np.array_equal(words(base,offsets),patch['before'])
    assert np.array_equal(words(proposed,offsets),patch['after'])
print('WSP_BELL_WORD_CHECK',json.dumps({'base_sha256':identity['base_sha256'],'edited_sha256':identity['edited_sha256'],
      'patch_sha256':identity['patch_sha256'],'plan_sha256':identity['plan_sha256'],'exact_words_compared_each':len(offsets),
      'base_read_only':True,'tensor_headers':manifest,'policy_calls':0},sort_keys=True),flush=True)
