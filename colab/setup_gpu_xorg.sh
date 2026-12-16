#!/usr/bin/env bash
# Setup GPU-backed Xorg on display :1 for AI2-THOR 2.1.0 hardware rendering (D27).
# Extracts NVIDIA userspace Xorg drivers without touching system CUDA/driver modules.
set -eo pipefail

echo "=== 1. Installing xserver-xorg-core and mesa-utils ==="
apt-get -qq update >/dev/null && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y xserver-xorg-core mesa-utils >/dev/null

echo "=== 2. Preparing NVIDIA driver userspace modules ==="
TARGET=/content/nvidia_driver
TARBALL=/content/drive/MyDrive/VLA-project/envs/nvidia_driver-580.82.07.tar.zst
INSTALLER=/content/NVIDIA-Linux-x86_64-580.82.07.run

if [ ! -d $TARGET ]; then
  if [ -f $TARBALL ]; then
    echo "Unpacking cached driver archive from Drive..."
    tar -I zstd -xf $TARBALL -C /content
  else
    echo "Downloading NVIDIA 580.82.07 installer..."
    if [ ! -f $INSTALLER ]; then
      curl -sL --retry 5 -o $INSTALLER https://us.download.nvidia.com/XFree86/Linux-x86_64/580.82.07/NVIDIA-Linux-x86_64-580.82.07.run
    fi
    echo "Extracting NVIDIA driver userspace modules..."
    sh $INSTALLER --extract-only --target $TARGET
  fi
fi


echo "=== 4. Configuring Xorg for NVIDIA GPU display :1 ==="
BUS_ID=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1 | awk -F: '{printf "PCI:%d:%d:%d", $2, $3, 0}')

mkdir -p /usr/lib/xorg/modules/drivers /usr/lib/xorg/modules/extensions $TARGET/extensions
ln -sf $TARGET/nvidia_drv.so /usr/lib/xorg/modules/drivers/nvidia_drv.so
ln -sf $TARGET/libglxserver_nvidia.so.580.82.07 /usr/lib/xorg/modules/extensions/libglxserver_nvidia.so
ln -sf $TARGET/libglxserver_nvidia.so.580.82.07 $TARGET/libglxserver_nvidia.so
ln -sf $TARGET/libglxserver_nvidia.so.580.82.07 $TARGET/extensions/libglxserver_nvidia.so

chmod +x $TARGET/nvidia-xconfig
$TARGET/nvidia-xconfig -a --allow-empty-initial-configuration --busid="$BUS_ID" -o /etc/X11/xorg-nvidia.conf

echo "=== 5. Starting GPU Xorg on :1 ==="
pkill -9 Xorg || true
rm -f /tmp/.X1-lock /tmp/.X11-unix/X1
setsid nohup /usr/lib/xorg/Xorg :1 -config /etc/X11/xorg-nvidia.conf -noreset +extension GLX +extension RANDR +extension RENDER > /content/xorg.log 2>&1 < /dev/null &
sleep 3

for i in {1..10}; do
  if DISPLAY=:1 xdpyinfo >/dev/null 2>&1; then
    echo "Xorg :1 is UP"
    break
  fi
  sleep 1
done

if ! DISPLAY=:1 xdpyinfo >/dev/null 2>&1; then
  echo "Xorg :1 failed to start. Tail of /content/xorg.log:"
  tail -n 20 /content/xorg.log
  exit 1
fi

echo "=== 6. Testing GPU OpenGL renderer on :1 ==="
DISPLAY=:1 glxinfo -B | grep -E 'OpenGL vendor|OpenGL renderer|OpenGL version'
echo "GPU Xorg setup SUCCESS on display :1"

