#!/usr/bin/env bash
set -euo pipefail

ROOT=${WSP_RUNTIME_ROOT:-/content/lingbot_v1_wsp}
DRIVE=${WSP_DRIVE_ROOT:-$ROOT/staging}
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
MODE=${1:-all}
[[ $MODE == all || $MODE == weights || $MODE == deps || $MODE == policy || $MODE == sim ]] || { printf '%s\n' 'Usage: prepare_colab.sh [all|weights|deps|policy|sim]' >&2; exit 2; }
if [[ ${WSP_STAGE_LOCAL:-1} == 1 ]]; then
    DRIVE="$ROOT/staging"
    printf '%s\n' 'Using temporary Colab storage. Copy completed runs to a persistent location before disconnecting.'
else
    [[ -d "$DRIVE" ]] && mountpoint -q /content/drive || { printf '%s\n' 'Set WSP_DRIVE_ROOT to a directory on mounted Google Drive, or use local staging.' >&2; exit 2; }
fi
mkdir -p "$ROOT" "$DRIVE/logs"
exec > >(tee -a "$DRIVE/logs/setup-$MODE-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1

LINGBOT_REV=fbf10a91df806cb8a5807f8fe1052dc7c6d1d3ef
ROBOTWIN_REV=13c3c47ff4312dd62484bcd51be034af55c062d1
LEROBOT_REV=0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
CUROBO_REV=d64c4b005459db10c5dd867d8b30a87d5bda9bdb
WEIGHT_REV=3e0c7c476bde3daaac00f79f3741a292a299f60a
MODEL_SHA=12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752
NORM_SHA=288596218d01c380c8c8333973898e27cf66eccf61c786965b9bccd8b39e856a
QWEN_REV=66285546d2b821cf421d4f5eb2576359d3770cd3
ASSET_REV=981caecb31217ba118ceecacf6862efba036dc6c

export UV_CACHE_DIR="$ROOT/uv-cache" UV_PYTHON_INSTALL_DIR="$ROOT/managed-python"
export HF_HOME="$ROOT/huggingface" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PIP_DISABLE_PIP_VERSION_CHECK=1 GIT_LFS_SKIP_SMUDGE=1
LINGBOT="$ROOT/lingbot-vla"
ROBOTWIN="$ROOT/RoboTwin"
MODEL="$ROOT/model"
STORED_MODEL="$DRIVE/weights/lingbot-vla-4b-posttrain-robotwin/$WEIGHT_REV"
QWEN="$ROOT/Qwen2.5-VL-3B-Instruct"

verify_sha() { printf '%s  %s\n' "$1" "$2" | sha256sum -c -; }

checkout() {
    local remote=$1 revision=$2 target=$3
    if [[ ! -d "$target/.git" ]]; then
        git init -q "$target"
        git -C "$target" remote add origin "$remote"
    fi
    if [[ "$(git -C "$target" remote get-url origin)" != "$remote" ]]; then
        printf 'Unexpected remote for %s\n' "$target" >&2
        return 1
    fi
    if [[ "$(git -C "$target" rev-parse HEAD 2>/dev/null || true)" != "$revision" ]]; then
        git -C "$target" fetch --depth 1 origin "$revision"
        git -C "$target" checkout --detach "$revision"
    fi
    git -C "$target" rev-parse HEAD
}

if [[ $MODE != weights ]]; then
    nvidia-smi --query-gpu=name,pci.bus_id,driver_version,memory.total --format=csv
    GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
    case "$GPU" in
        *A100*) export TORCH_CUDA_ARCH_LIST=8.0 ;;
        *L4*) export TORCH_CUDA_ARCH_LIST=8.9 ;;
        *T4*) [[ $MODE == sim ]] || { printf '%s\n' 'T4 is available for the simulator-only mode.' >&2; exit 3; }; export TORCH_CUDA_ARCH_LIST=7.5 ;;
        *) printf 'Requested A100 or L4, assigned %s\n' "$GPU" >&2; exit 3 ;;
    esac
fi

if [[ $MODE != weights && $MODE != policy ]]; then
    if ! command -v vulkaninfo >/dev/null || ! command -v ffmpeg >/dev/null; then
        apt-get update -qq
        apt-get install -y -qq vulkan-tools libvulkan1 libegl1 libgl1 libomp5 ffmpeg
    fi
    mkdir -p "$ROOT/xdg-runtime"
    chmod 700 "$ROOT/xdg-runtime"
    export XDG_RUNTIME_DIR="$ROOT/xdg-runtime"
    if [[ -f "$ROOT/graphics.env" ]]; then source "$ROOT/graphics.env"; fi
    unset DISPLAY
    VULKAN_LOG="$DRIVE/logs/vulkan-summary.txt"
    if ! vulkaninfo --summary > "$VULKAN_LOG" 2>&1 || ! grep -Eiq 'vendorID[[:space:]]*=[[:space:]]*0x10de|deviceName.*NVIDIA' "$VULKAN_LOG"; then
        cat "$VULKAN_LOG"
        if [[ ! -f "$SCRIPT_DIR/prepare_l4_vulkan.sh" ]]; then
            printf '%s\n' 'The assigned NVIDIA device is not exposed to Vulkan.' >&2
            exit 3
        fi
        case "$GPU" in
            *A100*) vulkan_tag='NVIDIA A100' ;;
            *L4*) vulkan_tag='NVIDIA L4' ;;
            *T4*) vulkan_tag='T4' ;;
        esac
        WSP_VULKAN_GPU_TAG="$vulkan_tag" bash "$SCRIPT_DIR/prepare_l4_vulkan.sh"
        source "$ROOT/graphics.env"
        vulkaninfo --summary > "$VULKAN_LOG" 2>&1
    fi
    cat "$VULKAN_LOG"
    if [[ ! -x /usr/local/cuda-12.8/bin/nvcc || ! -x /usr/bin/g++-12 ]]; then
        apt-get update -qq
        apt-get install -y -qq --no-install-recommends cuda-compiler-12-8=12.8.2-1 \
            cuda-cudart-dev-12-8 cuda-driver-dev-12-8 gcc-12 g++-12 ninja-build
    fi
fi

BOOT="$ROOT/bootstrap-tools"
if [[ ! -x "$BOOT/bin/uv" ]]; then
    (
        flock -x 9
        if [[ ! -x "$BOOT/bin/uv" ]]; then
            python3 -m pip install --target "$BOOT" 'huggingface_hub==0.34.4' 'uv==0.8.22'
        fi
    ) 9>"$ROOT/bootstrap.lock"
fi
UV="$BOOT/bin/uv"

if [[ $MODE != deps && $MODE != sim ]]; then
export WSP_WEIGHTS_DIR="$MODEL" WSP_STORED_MODEL="$STORED_MODEL"
export WSP_MODEL_SHA="$MODEL_SHA" WSP_WEIGHT_REV="$WEIGHT_REV"
PYTHONPATH="$BOOT${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
import hashlib
import json
import shutil
from pathlib import Path
import os

from huggingface_hub import hf_hub_download

repo = 'robbyant/lingbot-vla-4b-posttrain-robotwin'
revision = os.environ['WSP_WEIGHT_REV']
local = Path(os.environ['WSP_WEIGHTS_DIR'])
drive = Path(os.environ['WSP_STORED_MODEL'])
expected = os.environ['WSP_MODEL_SHA']
local_only = (os.environ.get('WSP_STAGE_LOCAL', '1') == '1'
              and os.environ.get('WSP_RESTORE_LOCAL_ONLY', '1') == '1')
local.mkdir(parents=True, exist_ok=True)
drive.mkdir(parents=True, exist_ok=True)

def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

files = {}
for name in ('config.json', 'lingbotvla_cli.yaml', 'model.safetensors'):
    original = drive / name
    staged = local / name
    if original.is_file() and name == 'model.safetensors':
        if original.stat().st_size != 16_789_932_052:
            raise RuntimeError(f'Existing Drive copy has incorrect size: {original}')
        if not staged.exists():
            partial = staged.with_suffix('.part')
            shutil.copyfile(original, partial)
            partial.replace(staged)
        if digest(staged) != expected:
            raise RuntimeError(f'Unverified model wire bytes: {staged}')
        files[name] = {'bytes': staged.stat().st_size, 'sha256': expected}
        continue
    source = Path(hf_hub_download(repo, name, revision=revision, local_dir=local, token=False))
    source_sha = digest(source)
    files[name] = {'bytes': source.stat().st_size, 'sha256': source_sha}
    if name == 'model.safetensors' and (source.stat().st_size != 16_789_932_052 or source_sha != expected):
        raise RuntimeError('The downloaded safetensors file differs from the published release.')
    if local_only:
        continue
    if original.exists() and digest(original) != source_sha:
        raise RuntimeError(f'Existing Drive file differs from the official revision: {original}')
    if not original.exists():
        partial = original.with_name(original.name + '.part')
        shutil.copyfile(source, partial)
        if digest(partial) != source_sha:
            raise RuntimeError(f'Drive copy verification failed: {partial}')
        partial.replace(original)

receipt = {'repo_id': repo, 'revision': revision, 'files': files}
(drive / 'source.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(f'Verified official checkpoint stored at {local if local_only else drive}.')
PY
fi
if [[ $MODE == weights ]]; then exit 0; fi

(
    flock -x 9
    checkout https://github.com/Robbyant/lingbot-vla.git "$LINGBOT_REV" "$LINGBOT"
) 9>"$ROOT/lingbot-checkout.lock"
if [[ $MODE != policy ]]; then checkout https://github.com/RoboTwin-Platform/RoboTwin.git "$ROBOTWIN_REV" "$ROBOTWIN"; fi
if [[ $MODE != sim ]]; then checkout https://github.com/huggingface/lerobot.git "$LEROBOT_REV" "$ROOT/lerobot"; fi
if [[ $MODE != policy ]]; then checkout https://github.com/NVlabs/curobo.git "$CUROBO_REV" "$ROBOTWIN/envs/curobo"; fi
verify_sha "$NORM_SHA" "$LINGBOT/assets/norm_stats/robotwin_all_new.json"

export WSP_SIM="$ROBOTWIN" WSP_PROCESSOR="$QWEN" WSP_QWEN_REV="$QWEN_REV" WSP_ASSET_REV="$ASSET_REV"
export WSP_PREP_MODE="$MODE"
PYTHONPATH="$BOOT${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
import hashlib
from pathlib import Path
import os
import zipfile

from huggingface_hub import hf_hub_download, snapshot_download

if os.environ['WSP_PREP_MODE'] != 'sim':
    snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct', revision=os.environ['WSP_QWEN_REV'],
                      local_dir=os.environ['WSP_PROCESSOR'], token=False,
                      allow_patterns=['config.json','preprocessor_config.json','tokenizer.json',
                                      'tokenizer_config.json','merges.txt','vocab.json','chat_template.json'])
if os.environ['WSP_PREP_MODE'] == 'policy':
    raise SystemExit(0)
sim = Path(os.environ['WSP_SIM'])
stamp = sim / 'assets' / '.wsp-clean-assets-981caec'
if not stamp.exists():
    checksums = {
        'objects.zip': '6aa56b3cf1e1064f7c809308144da36b00815f8b137fef2d7e4de856f8becf27',
        'embodiments.zip': '6b87d7d55e106d8ff25917e0538eb1e177fc549280e8a742a8cec3cb9f953fc6',
    }
    for name, expected in checksums.items():
        archive = Path(hf_hub_download('TianxingChen/RoboTwin2.0', name, repo_type='dataset',
                                      revision=os.environ['WSP_ASSET_REV'], token=False))
        with archive.open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != expected:
                raise RuntimeError(f'Asset checksum mismatch: {name}')
        with zipfile.ZipFile(archive) as payload:
            payload.extractall(sim / 'assets')
    stamp.write_text(os.environ['WSP_ASSET_REV'] + '\n')
PY

VLA_PY="$ROOT/vla/bin/python"
SIM_PY="$ROOT/sim/bin/python"
if [[ $MODE != sim && ! -x "$VLA_PY" ]]; then "$UV" venv --python 3.12 "$ROOT/vla"; fi
if [[ $MODE != policy && ! -x "$SIM_PY" ]]; then "$UV" venv --python 3.10 "$ROOT/sim"; fi
export MAX_JOBS=4
if [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-12.8
    export PATH="$CUDA_HOME/bin:$PATH"
fi
if [[ -x /usr/bin/gcc-12 && -x /usr/bin/g++-12 ]]; then
    export CC=/usr/bin/gcc-12 CXX=/usr/bin/g++-12
fi

if [[ $MODE != sim ]]; then
"$UV" pip install --python "$VLA_PY" torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu128
"$UV" pip install --python "$VLA_PY" numpy==1.26.4 transformers==4.51.3 datasets==3.6.0 pyarrow==19.0.1 \
    diffusers==0.35.2 jsonlines==4.0.0 av==13.1.0 \
    draccus==0.10.0 safetensors accelerate torchdata blobfile omegaconf ipdb packaging tqdm \
    opencv-python-headless==4.10.0.84 setuptools PyYAML torchcodec==0.6.0 einops pillow \
    'websockets==15.0.1' 'msgpack==1.1.1' imageio h5py deepdiff termcolor
"$UV" pip install --python "$VLA_PY" --no-deps numpydantic==1.9.0 -e "$ROOT/lerobot" -e "$LINGBOT"
"$UV" pip install --python "$VLA_PY" --no-deps \
    'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
fi

if [[ $MODE == policy ]]; then
    cd "$LINGBOT"
    QWEN25_PATH="$QWEN" "$VLA_PY" -c 'import torch; from deploy import lingbot_robotwin_policy_rep; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
    "$UV" pip freeze --python "$VLA_PY" > "$DRIVE/logs/packages-policy.txt"
    exit 0
fi

"$UV" pip install --python "$SIM_PY" torch==2.4.1 torchvision==0.19.1 \
    --index-url https://download.pytorch.org/whl/cu121
"$UV" pip install --python "$SIM_PY" numpy==1.26.4 scipy==1.10.1 sapien==3.0.0b1 mplib==0.2.1 \
    gymnasium==0.29.1 open3d==0.18.0 trimesh==4.4.3 transforms3d==0.4.2 toppra==0.6.3 \
    imageio==2.34.2 'pyglet<2' ffmpeg-python opencv-python-headless==4.10.0.84 PyYAML pydantic \
    'msgpack==1.1.1' 'websockets==15.0.1' h5py setuptools==69.5.1 setuptools_scm wheel ninja \
    'zarr<3' moviepy matplotlib termcolor av huggingface_hub==0.25.0 warp-lang==1.12.0 openai
SETUPTOOLS_SCM_PRETEND_VERSION=0.7.8 "$UV" pip install --python "$SIM_PY" \
    --no-build-isolation -e "$ROBOTWIN/envs/curobo"

# Apply the two dependency fixes from RoboTwin's official installer in the isolated sim environment.
"$SIM_PY" - <<'PY'
from importlib.util import find_spec
from pathlib import Path

changes = {
    ('sapien', 'wrapper/urdf_loader.py'): [('open(urdf_file, "r")', 'open(urdf_file, "r", encoding="utf-8")'),
                                        ('open(srdf_file, "r")', 'open(srdf_file, "r", encoding="utf-8")')],
    ('mplib', 'planner.py'): [('np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:',
                              'np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:')],
}
for (module, filename), replacements in changes.items():
    path = Path(find_spec(module).origin).parent / filename
    text = path.read_text()
    for old, new in replacements:
        if old not in text and new not in text:
            raise RuntimeError(f'Official installer fix could not be located: {path}')
        text = text.replace(old, new)
    path.write_text(text)
    print(f'Applied documented dependency fix to {module}/{filename}')
PY

cd "$ROBOTWIN"
"$SIM_PY" script/update_embodiment_config_path.py
timeout 180 "$SIM_PY" script/test_render.py | tee "$DRIVE/logs/sapien-render-context.txt"
grep -q 'Render Well' "$DRIVE/logs/sapien-render-context.txt"
"$SIM_PY" -c 'import torch, sapien, mplib, curobo; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
"$UV" pip freeze --python "$SIM_PY" > "$DRIVE/logs/packages-sim.txt"
if [[ $MODE != sim ]]; then
    cd "$LINGBOT"
    QWEN25_PATH="$QWEN" "$VLA_PY" -c 'import torch; from deploy import lingbot_robotwin_policy_rep; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
    "$UV" pip freeze --python "$VLA_PY" > "$DRIVE/logs/packages-policy.txt"
fi
printf '%s\n' 'Setup and SAPIEN render context passed. Run the policy smoke test to verify rendered frames and scoring.'
