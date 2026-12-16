#!/usr/bin/env bash
# Feasibility probe: what OpenGL / Vulkan / sudo capabilities does WSL Ubuntu have?
# Run from Windows:  wsl -d Ubuntu -- bash /mnt/d/VLA-/feasibility/probe_wsl_gl.sh
echo "== user / sudo"
whoami
if sudo -n true 2>/dev/null; then echo "SUDO_OK (passwordless)"; else echo "SUDO_NEEDS_PASSWORD"; fi
echo "== DRI drivers present"
ls /usr/lib/x86_64-linux-gnu/dri/ 2>/dev/null | tr '\n' ' '; echo
echo "== relevant packages"
dpkg -l | grep -E 'mesa-utils|libgl1-mesa-dri|libegl-mesa|xvfb|vulkan|libqt5' | awk '{print $2, $3}'
echo "== glxinfo (WSLg display :0)"
export DISPLAY=:0
if command -v glxinfo >/dev/null; then glxinfo -B 2>&1 | grep -E 'OpenGL renderer|OpenGL version|OpenGL core profile version|direct rendering'; else echo "glxinfo not installed"; fi
echo "== eglinfo"
if command -v eglinfo >/dev/null; then eglinfo -B 2>&1 | grep -iE 'renderer|version' | head -8; else echo "eglinfo not installed"; fi
echo "== vulkaninfo"
if command -v vulkaninfo >/dev/null; then vulkaninfo --summary 2>&1 | grep -E 'deviceName|driverName|apiVersion' | head -6; else echo "vulkaninfo not installed"; fi
echo "== conda / uv"
command -v conda uv micromamba 2>&1
