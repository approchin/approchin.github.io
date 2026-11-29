#!/usr/bin/env bash
set -euo pipefail

ROOT=${WSP_RUNTIME_ROOT:-/content/lingbot_v1_wsp}
VERSION=580.82.07
PREFIX="$ROOT/nvidia"
BASE=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
[[ "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)" == "$VERSION" ]]
mkdir -p "$PREFIX" "$ROOT/xdg-runtime"
chmod 700 "$ROOT/xdg-runtime"

unpack() {
    local package=$1 expected=$2 path="$PREFIX/$1"
    if [[ ! -s "$path" ]]; then
        curl --fail --location --silent --show-error --retry 2 --connect-timeout 20 --max-time 240 \
            "$BASE/$package" -o "$path.part"
        mv "$path.part" "$path"
    fi
    printf '%s  %s\n' "$expected" "$path" | sha256sum -c -
    dpkg-deb -x "$path" "$PREFIX"
}

legacy="$PREFIX/libnvidia-gl-580.deb"
gl=libnvidia-gl-580_580.82.07-0ubuntu1_amd64.deb
if [[ -f "$legacy" && ! -e "$PREFIX/$gl" ]]; then ln "$legacy" "$PREFIX/$gl"; fi
unpack "$gl" 57357a4fe940462aa14866a282d5085976f313637fd240baca8b99956b9cd627
unpack libnvidia-gpucomp-580_580.82.07-0ubuntu1_amd64.deb 9bcfc0a0a9effb8f5ae06f49e7b523e74da4e55fe413f15b2dad1651ae4bae81

export NVIDIA_WSP_ROOT="$ROOT"
python3 - <<'PY'
from pathlib import Path
import json
import os
import shlex
import subprocess

root = Path(os.environ['NVIDIA_WSP_ROOT'])
prefix = root / 'nvidia'
lib = prefix / 'usr/lib/x86_64-linux-gnu'
original = prefix / 'usr/share/vulkan/icd.d/nvidia_icd.json'
base = json.loads(original.read_text())
context = {**os.environ, 'XDG_RUNTIME_DIR': str(root / 'xdg-runtime')}
context.pop('DISPLAY', None)
device_tag = os.environ.get('WSP_VULKAN_GPU_TAG', 'NVIDIA L4')
if device_tag not in ('NVIDIA L4', 'T4', 'NVIDIA A100'):
    raise RuntimeError(f'Unsupported Vulkan test device: {device_tag}')
library_path = str(lib) + ':' + context.get('LD_LIBRARY_PATH', '')
context['LD_LIBRARY_PATH'] = library_path
for name in ('libGLX_nvidia', 'libEGL_nvidia'):
    dll = lib / f'{name}.so.580.82.07'
    if not dll.is_file():
        continue
    base['ICD']['library_path'] = str(dll)
    manifest = prefix / f'{name}.json'
    manifest.write_text(json.dumps(base))
    env = {**context, 'VK_DRIVER_FILES': str(manifest), 'VK_ICD_FILENAMES': str(manifest)}
    result = subprocess.run(['vulkaninfo','--summary'], env=env, capture_output=True, text=True, timeout=45)
    summary = result.stdout + result.stderr
    print(name, summary, flush=True)
    (root / f'{name}-summary.txt').write_text(summary)
    if result.returncode == 0 and device_tag in summary and '0x10de' in summary:
        (root / 'graphics.env').write_text(
            f'export LD_LIBRARY_PATH={shlex.quote(str(lib))}:${{LD_LIBRARY_PATH:-}}\n'
            f'export VK_DRIVER_FILES={shlex.quote(str(manifest))}\n'
            f'export VK_ICD_FILENAMES={shlex.quote(str(manifest))}\n'
        )
        break
else:
    raise SystemExit(f'The matching user-mode driver did not expose {device_tag} to Vulkan.')
PY
