"""Feasibility probe: can we get a (GPU) OpenGL context inside WSL?

Tries GLX on the WSLg X server (DISPLAY=:0) and headless EGL. Prints the renderer
string: 'D3D12 (NVIDIA GeForce RTX 4050 ...)' = GPU-accelerated via Mesa d3d12;
'llvmpipe' = CPU software rendering.
Run:  ~/mamba/envs/probe/bin/python /mnt/d/VLA-/feasibility/probe_gl.py
"""
import os
import moderngl

os.environ.setdefault("DISPLAY", ":0")
for backend in ("glx", "egl"):
    try:
        kw = {"backend": backend} if backend == "egl" else {}
        ctx = moderngl.create_context(standalone=True, **kw)
        print(f"[{backend}] renderer={ctx.info['GL_RENDERER']!r} version={ctx.info['GL_VERSION']!r}")
        ctx.release()
    except Exception as e:  # noqa: BLE001 - probe script, report everything
        print(f"[{backend}] FAILED: {type(e).__name__}: {e}")
