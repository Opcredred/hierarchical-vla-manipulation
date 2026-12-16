"""ALFRED feasibility smoke test: AI2-THOR 2.1.0 (the version pinned by ALFRED).

Mirrors ALFRED's own scripts/check_thor.py, plus: an ALFRED-style Initialize in a kitchen
(FloorPlan1) and a bathroom (FloorPlan401) at 300x300 (ALFRED's screen size), step throughput,
and an interaction (OpenObject) using the 2.1.0 API.
"""
import time

from ai2thor.controller import Controller

T0 = time.time()
def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)

c = Controller()
c.start(x_display="0", player_screen_width=300, player_screen_height=300)
log(f"THOR started (ai2thor 2.1.0)")
ev = c.step(dict(action="MoveAhead"))
log(f"check_thor: frame {ev.frame.shape}")

for scene in ("FloorPlan1", "FloorPlan401"):
    c.reset(scene)
    ev = c.step(dict(action="Initialize", gridSize=0.25, cameraY=0.75, renderImage=True,
                     renderDepthImage=False, renderClassImage=False, renderObjectImage=True,
                     visibilityDistance=1.5))
    n, t = 60, time.time()
    for i in range(n):
        ev = c.step(dict(action=["MoveAhead", "RotateRight", "MoveBack", "RotateLeft"][i % 4]))
    fps = n / (time.time() - t)
    log(f"{scene}: {fps:.1f} steps/s, frame {ev.frame.shape}, mean px {ev.frame.mean():.1f}, "
        f"objects {len(ev.metadata['objects'])}")
    openable = [o for o in ev.metadata["objects"] if o["openable"]]
    if openable:
        ev = c.step(dict(action="OpenObject", objectId=openable[0]["objectId"], forceAction=True))
        log(f"  OpenObject({openable[0]['objectType']}) success={ev.metadata['lastActionSuccess']}")
c.stop()
log("DONE")
