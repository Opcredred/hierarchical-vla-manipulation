#!/usr/bin/env bash
# Which shared libs does CoppeliaSim's Qt xcb platform plugin miss on this system?
C=/mnt/d/VLA-/third_party/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
export LD_LIBRARY_PATH=$C:/usr/lib/wsl/lib
ls $C/platforms 2>/dev/null || find $C -name "libqxcb.so*" | head
P=$(find $C -name "libqxcb.so" | head -1); echo "plugin: $P"
ldd $P | grep "not found"
ldd $C/libQt5XcbQpa.so.5 2>/dev/null | grep "not found"
