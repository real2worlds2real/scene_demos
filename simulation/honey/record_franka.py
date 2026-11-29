"""Execute the pour path on the supplied Franka controller and save link poses."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from pour_plan import DURATION, FPS, GRIP_LOCAL, TIP_DISTANCE, SLOW_DURATION, cup_pose, slow_cup_pose

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parents[1]/'isaac'))
parser = argparse.ArgumentParser()
parser.add_argument('--gpu', type=int, required=True)
parser.add_argument('--slow', action='store_true')
parser.add_argument('--low', action='store_true')
parser.add_argument('--output', type=Path)
args = parser.parse_args()
duration = SLOW_DURATION if args.slow else DURATION
def path(t):
    return slow_cup_pose(t,low=args.low) if args.slow else cup_pose(t)
from isaacsim import SimulationApp
app = SimulationApp({'headless':True, 'width':640, 'height':360,
                     'active_gpu':args.gpu, 'physics_gpu':args.gpu, 'multi_gpu':False})
try:
    from common import sim as S
    from common.franka import Franka
    from pxr import Usd, UsdGeom
    sequence = [0, 0, 0, -2.356, 0, 2.353, .785]
    joints = {f'panda_joint{i+1}':value for i,value in enumerate(sequence)}
    joints.update(panda_finger_joint1=.012, panda_finger_joint2=.012)
    sim = S.Sim(device='cpu', default_material=(1.,1.,0.))
    robot = Franka(sim, base_pos=(0,0,0), init_q=joints, finger_open=.012, arm_gains=(700.,67.))
    sim.start()
    robot.initialize()
    _, quaternion = robot.hand_pose()
    hand_level = Rotation.from_quat(quaternion[[1,2,3,0]])
    names = list(robot.art.body_names)
    root_prim = sim.stage.GetPrimAtPath('/World/Franka')
    prims = [root_prim.GetChild(name) for name in names]
    assert all(prim.IsValid() for prim in prims)
    frames = []
    def command(time):
        position, tilt = path(time)
        hand = tilt * hand_level
        offset = np.array([0,0,TIP_DISTANCE])
        hand_pos = position + tilt.apply(GRIP_LOCAL) - hand.apply(offset)
        robot.set_target(hand_pos, hand.as_quat()[[3,0,1,2]], False)
        return hand_pos, hand
    for _ in range(120):
        command(0)
        sim.step()
    for i in range(round(duration * 60)+1):
        time = i/60
        desired_pos, desired_rot = command(time)
        sim.step()
        if i % 2:
            continue
        position, qr = robot.hand_pose()
        rot = Rotation.from_quat(qr[[1,2,3,0]])
        tilt = rot * hand_level.inv()
        actual_cup = position + rot.apply([0,0,TIP_DISTANCE]) - tilt.apply(GRIP_LOCAL)
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        links = {}
        for name, prim in zip(names, prims):
            transform = cache.GetLocalToWorldTransform(prim)
            links[name] = np.asarray(transform).T.tolist()
        frames.append(dict(t=time, cup=actual_cup.tolist(), rotation=tilt.as_quat().tolist(),
                           hand_error_mm=1000*float(np.linalg.norm(position-desired_pos)),
                           angle_error_deg=float(np.rad2deg((rot.inv()*desired_rot).magnitude())),
                           links=links))
    error = max(f['hand_error_mm'] for f in frames)
    (args.output or root/'franka-motion.json').write_text(json.dumps({'frames':frames, 'max_hand_error_mm':error}))
    print('FRANKA_DONE', len(frames), 'max tracking error mm', round(error,2), flush=True)
finally:
    app.close()
