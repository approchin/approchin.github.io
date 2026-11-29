from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess

root=Path(os.environ.get('WSP_RUNTIME_ROOT', '/content/lingbot_v1_wsp')).resolve()
state=root/'failure_atlas'
checkpoint=(root/'model').resolve()
state.mkdir(exist_ok=True)
expected={
    'model.safetensors': '12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752',
    'config.json':'49eb50c482ef102ef39a524556414c7aedb4fb791a443b3b3280049882522437',
    'lingbotvla_cli.yaml':'ac7afeb1c71e31d5b5ba92fa600d783ea7eb339783d66d09ed1b12892645fb4c',
}
revision={'lingbot-vla':'fbf10a91df806cb8a5807f8fe1052dc7c6d1d3ef','RoboTwin':'13c3c47ff4312dd62484bcd51be034af55c062d1'}
for name, sha in revision.items():
    actual=subprocess.check_output(['git','-C',str(root/name),'rev-parse','HEAD'],text=True).strip()
    if actual!=sha:
        raise ValueError(f'Official source revision differs for {name}')
files={}
if {p.name for p in checkpoint.glob('*.safetensors')}!={'model.safetensors'}:
    raise ValueError('Encountered a second tensor file in original checkpoint directory')
def sha256(path):
    with path.open('rb') as data:
        return hashlib.file_digest(data,'sha256').hexdigest()
cfg=root/'RoboTwin/task_config/demo_randomized.yml'
catalog=root/'RoboTwin/task_config/_eval_step_limit.yml'
config_digest=sha256(cfg)
if config_digest!='a5a371f17188f602ff611154efce5299836a01a5e16d4b0f9b4bdbf6c714eb89':
    raise ValueError('Official Randomized config differs from the checked-in snapshot')
if sha256(catalog)!='41c62bd26184977bae45aee555edd0cc21de5cddf560c2595921fc23a1e3b551':
    raise ValueError('Official task catalog differs')
for name, hash_expected in expected.items():
    path=checkpoint/name
    digest=sha256(path)
    if digest!=hash_expected:
        raise ValueError(f'Official SHA-256 mismatch for {name}')
    files[name]={'sha256':digest,'bytes':path.stat().st_size}
    print('verified',name,flush=True)
for name in expected:
    p=checkpoint/name
    p.chmod(stat.S_IMODE(p.stat().st_mode)&~0o222)
    files[name]['permissions']=oct(stat.S_IMODE(p.stat().st_mode))
checkpoint.chmod(stat.S_IMODE(checkpoint.stat().st_mode)&~0o222)
receipt={
    'schema':'lingbot-atlas-frozen-source-v1',
    'time_utc':datetime.now(timezone.utc).isoformat(),
    'source':'robbyant/lingbot-vla-4b-posttrain-robotwin',
    'revision':'3e0c7c476bde3daaac00f79f3741a292a299f60a','depth':False,
    'checkpoint_directory':str(checkpoint),'source_revisions':revision,'files':files,
    'checkpoint_directory_mode':oct(stat.S_IMODE(checkpoint.stat().st_mode)),
    'randomized_yaml_sha256':config_digest,
    'reported_gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader'],text=True).strip(),
}
part=state/'official_baseline_receipt.json.part'
part.write_text(json.dumps(receipt,indent=2)+'\n')
part.replace(state/'official_baseline_receipt.json')
print('official checkpoint frozen',flush=True)
