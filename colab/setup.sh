#!/usr/bin/env bash
# Per-session Colab setup (idempotent; re-running is cheap). Logs to Drive: runs/colab_logs/setup_<host>_<time>.log
# Usage (notebook): !bash /content/drive/MyDrive/VLA-project/repo/colab/setup.sh [envs...]
#   envs: which simulator envs this session needs (default: calvin rlbench alfred)
set -o pipefail
PROJ=/content/drive/MyDrive/VLA-project
mkdir -p $PROJ/runs/colab_logs $PROJ/envs $PROJ/archive/installers $PROJ/data $PROJ/results
LOG=$PROJ/runs/colab_logs/setup_$(hostname)_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }
ENVS=${@:-calvin rlbench alfred}
[ "$ENVS" = "none" ] && ENVS=""      # download-only sessions need no simulator envs

step "1/9 code: Drive repo -> /content/repo"
rm -rf /content/repo && cp -r $PROJ/repo /content/repo
source /content/repo/colab/vars.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU (CPU runtime)"
echo "cpus: $(nproc) | ram: $(free -g | awk '/Mem/{print $2}') GB | local disk free: $(df -BG --output=avail /content | tail -1)"

step "2/9 apt packages (X virtual framebuffer, GL, xcb/Qt libs for CoppeliaSim, 7z, zstd)"
apt-get -qq update >/dev/null && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y \
  xvfb x11-utils libgl1 libegl1 libglu1-mesa libgl1-mesa-dri libxkbcommon-x11-0 libxcb-xinerama0 libxcb-icccm4 \
  libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-xkb1 libxcb-shape0 libxrender1 \
  p7zip-full zstd rsync >/dev/null && echo "apt ok"

step "3/9 python deps for training (system python)"
# pinned to the laptop's training env (torch 2.14.0+cu126, transformers 5.17.0) so runs are comparable across machines
if ! python3 -c "import torch, transformers, sys; sys.exit(0 if torch.__version__.startswith('2.14.0') and transformers.__version__ == '5.17.0' else 1)" 2>/dev/null; then
  pip -q install --no-cache-dir "torch==2.14.0" "torchvision==0.29.0" --index-url https://download.pytorch.org/whl/cu126 2>&1 | tail -2
  pip -q install --no-cache-dir "transformers==5.17.0" 2>&1 | tail -2
fi
# Colab preinstalls torch add-ons built for ITS torch (torchaudio/torchcodec for CUDA 12.8, torchao, torchtune, torchdata).
# With the pinned torch they fail to load, and transformers imports torchaudio if present, so every model import breaks
# ("Could not import module 'Dinov2Model'", Entry 30). The laptop env has none of them -> remove them.
pip -q uninstall -y torchaudio torchcodec torchao torchtune torchdata 2>&1 | grep -v "not installed" | tail -1
pip -q install zstandard remotezip psutil gym sentencepiece 2>&1 | grep -v "already satisfied" | tail -2
python3 -c "import torch, transformers; from transformers import Dinov2Model, T5ForConditionalGeneration, AutoModel; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| transformers', transformers.__version__, '| model imports OK')"

step "4/9 third-party repos at the laptop's pinned commits -> $HVLA_THIRD_PARTY"
clone() {  # dir url commit [recurse]
  local d=$HVLA_THIRD_PARTY/$1
  if [ ! -d $d/.git ]; then
    git init -q $d && git -C $d remote add origin $2
  fi
  if [ "$(git -C $d rev-parse HEAD 2>/dev/null)" != "$3" ]; then
    git -C $d fetch -q --depth 1 origin $3 && git -C $d checkout -q $3
  fi
  [ "$4" = "recurse" ] && git -C $d submodule update -q --init --recursive --depth 1
  echo "$1 @ $(git -C $d rev-parse --short HEAD)"
}
mkdir -p $HVLA_THIRD_PARTY
clone calvin https://github.com/mees/calvin.git fa03f01f19c65920e18cf37398a9ce859274af76 recurse
clone PyRep https://github.com/stepjam/PyRep.git 8f420be8064b1970aae18a9cfbc978dfb15747ef
clone RLBench_peract https://github.com/MohitShridhar/RLBench.git ad991951bc53e4f3b73b803a75cf4b7d55295cf7
clone alfred https://github.com/askforalfred/alfred.git f91f4c0c96c7a29f33d0557f86b0a21035379b3b
clone pytorch_robotics_transformer https://github.com/maruya24/pytorch_robotics_transformer.git 9c7057ac72cd652d93b465f9d7b76ec98a42473e

step "5/9 CoppeliaSim V4.1.0 (cached on Drive)"
CS=CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
if [ ! -d $HVLA_THIRD_PARTY/$CS ]; then
  if [ ! -f $PROJ/archive/installers/$CS.tar.xz ]; then
    curl -sL --http1.1 --retry 10 -C - -o /content/$CS.tar.xz https://downloads.coppeliarobotics.com/V4_1_0/$CS.tar.xz \
      && cp /content/$CS.tar.xz $PROJ/archive/installers/
  else
    cp $PROJ/archive/installers/$CS.tar.xz /content/
  fi
  tar -xf /content/$CS.tar.xz -C $HVLA_THIRD_PARTY && rm -f /content/$CS.tar.xz
fi
# What PyRep's installer does to the CoppeliaSim folder; a restored (cached) env skips the install (Entry 31):
#  - libcoppeliaSim.so.1 link (PyRep loads that name)
#  - PyRep's own add-on script: the tarball ships an OLDER simAddOnScript_PyRep.lua whose functions do not match PyRep's
#    calls ("The call failed on the V-REP side" in every path planning call)
#  - allowOldEduRelease=7501 in system/usrset.txt (PyRep's "temp fix for CoppeliaSim 4.1")
ln -sf libcoppeliaSim.so $HVLA_THIRD_PARTY/$CS/libcoppeliaSim.so.1
cp $HVLA_THIRD_PARTY/PyRep/pyrep/backend/simAddOnScript_PyRep.lua $HVLA_THIRD_PARTY/$CS/
grep -q allowOldEduRelease $HVLA_THIRD_PARTY/$CS/system/usrset.txt || echo "allowOldEduRelease=7501" >> $HVLA_THIRD_PARTY/$CS/system/usrset.txt
ls -d $HVLA_THIRD_PARTY/$CS && ls $HVLA_THIRD_PARTY/$CS/libcoppeliaSim.so.1 && echo "CoppeliaSim ok"

step "6/9 micromamba + simulator envs ($ENVS), cached on Drive as tarballs keyed by build_env.sh"
if [ ! -x $MAMBA_ROOT_PREFIX/bin/micromamba ]; then
  mkdir -p $MAMBA_ROOT_PREFIX/bin && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C $MAMBA_ROOT_PREFIX bin/micromamba
fi
KEY=$(md5sum /content/repo/colab/build_env.sh | cut -c1-8)
for E in $ENVS; do
  if [ -x $MAMBA_ROOT_PREFIX/envs/$E/bin/python ]; then echo "env $E present"; continue; fi
  TARBALL=$PROJ/envs/$E-$KEY.tar.zst
  if [ -f $TARBALL ]; then
    mkdir -p $MAMBA_ROOT_PREFIX/envs && tar --zstd -xf $TARBALL -C $MAMBA_ROOT_PREFIX/envs && echo "env $E restored from Drive"
  else
    bash /content/repo/colab/build_env.sh $E && tar --zstd -cf /content/$E.tar.zst -C $MAMBA_ROOT_PREFIX/envs $E \
      && cp /content/$E.tar.zst $TARBALL && rm /content/$E.tar.zst && echo "env $E built and cached to Drive"
  fi
done

step "7/9 pretrained weights -> $HF_HOME"
HF_HUB_OFFLINE=0 python3 - <<'EOF'
from huggingface_hub import snapshot_download
for rid in ["facebook/dinov2-small", "sentence-transformers/all-MiniLM-L6-v2", "google/flan-t5-base"]:
    snapshot_download(rid, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "spiece*", "tokenizer*"])
    print("ok", rid)
EOF

step "8/9 GPU EGL for PyBullet/CALVIN + virtual display :99 (CoppeliaSim and AI2-THOR need an X server)"
# Colab ships NVIDIA's libEGL but registers only Mesa with glvnd, so PyBullet's EGL renderer fell back to llvmpipe
# (CPU). The laptop evaluations rendered on the NVIDIA GPU, so register NVIDIA's EGL (Entry 30).
if [ -f /usr/lib64-nvidia/libEGL_nvidia.so.0 ]; then
  echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0"}}'     > /usr/share/glvnd/egl_vendor.d/10_nvidia.json && echo "NVIDIA EGL registered"
fi
bash /content/repo/colab/ensure_display.sh

step "9/9 hot data -> local SSD ($HVLA_FAST)"
bash /content/repo/colab/stage_fast.sh
touch /content/.setup_done   # marker read by colab/nb.py (setup_done)
echo; echo "SETUP DONE $(date +%H:%M:%S) | log: $LOG"
