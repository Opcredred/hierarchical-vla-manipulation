"""AI2-THOR / RoboTHOR feasibility smoke test.

Checks, for each rendering platform:
  * launch the Unity player (Linux64 on the WSLg X server, or headless CloudRendering/Vulkan)
  * load a RoboTHOR apartment, an iTHOR kitchen and an iTHOR bathroom scene
  * measure navigation step throughput at 224x224 RGB
  * try an object interaction (OpenObject / PickupObject) in the kitchen
Usage:  python smoke_thor.py [Linux64|CloudRendering]
"""
import sys
import time

from ai2thor.controller import Controller

platform_name = sys.argv[1] if len(sys.argv) > 1 else "Linux64"
kw = {}
if platform_name == "CloudRendering":
    from ai2thor.platform import CloudRendering
    kw["platform"] = CloudRendering
else:
    from ai2thor.platform import Linux64
    kw["platform"] = Linux64

t0 = time.time()
c = Controller(scene="FloorPlan_Train1_1", agentMode="locobot", width=224, height=224,
               gridSize=0.25, rotateStepDegrees=30, snapToGrid=False, **kw)  # RoboTHOR challenge settings
print(f"[{platform_name}] launched in {time.time() - t0:.1f}s  version={c.server_class.__name__}")

for scene in ["FloorPlan_Train1_1", "FloorPlan1", "FloorPlan401"]:  # RoboTHOR apt, kitchen, bathroom
    ev = c.reset(scene=scene)
    n, t0 = 60, time.time()
    for i in range(n):
        ev = c.step(action=["MoveAhead", "RotateRight", "MoveBack", "RotateLeft"][i % 4])
    fps = n / (time.time() - t0)
    frame = ev.frame
    print(f"  scene={scene:20s} steps/s={fps:5.1f} frame={None if frame is None else frame.shape} "
          f"mean_px={None if frame is None else round(float(frame.mean()), 1)} objects={len(ev.metadata['objects'])}")

# Object interaction check (default agent can open/pick up; locobot cannot) in the kitchen
c.reset(scene="FloorPlan1", agentMode="default")
ev = c.last_event
openable = [o for o in ev.metadata["objects"] if o["openable"]]
pickable = [o for o in ev.metadata["objects"] if o["pickupable"]]
ev = c.step(action="OpenObject", objectId=openable[0]["objectId"], forceAction=True)
print(f"  OpenObject({openable[0]['objectType']}) success={ev.metadata['lastActionSuccess']}")
ev = c.step(action="PickupObject", objectId=pickable[0]["objectId"], forceAction=True)
print(f"  PickupObject({pickable[0]['objectType']}) success={ev.metadata['lastActionSuccess']} "
      f"err={ev.metadata['errorMessage'][:80]!r}")
c.stop()
print("DONE")
