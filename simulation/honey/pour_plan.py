"""Shot dimensions in metres. The tabletop is at z=0."""
import numpy as np
from scipy.spatial.transform import Rotation

FPS = 30
DURATION = 4.8
GRIP_LOCAL = np.array([-.073, 0, .025])
TIP_DISTANCE = .104
from geometry import CUP_BOXES, DISH_CENTER, DISH_TOP

def ease(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)

def cup_pose(time):
    pour = ease((time-.38)/1.36) * (1-ease((time-2.80)/1.25))
    lift = ease((time-3.04)/1.35)
    position = np.array([.515 - .025*lift, .005*pour, .093+.053*lift])
    rotation = Rotation.from_rotvec([0, np.deg2rad(-22 + 94*pour), 0])
    return position, rotation


SLOW_DURATION = 6.3

def slow_cup_pose(time, low=False):
    """Approach the pour angle gently and hold it through the discharge."""
    approach = ease((time-.38)/1.24)
    final_tilt = ease((time-1.42)/2.35)
    return_to_level = ease((time-4.92)/1.09)
    lift = ease((time-5.08)/1.11)
    angle = -22 + (70*approach + 25*final_tilt)*(1-return_to_level)
    lower = .021*ease((time-1.38)/.70)*(1-lift) if low else 0
    position = np.array([.515-.025*lift, .004*final_tilt, .094+.047*lift-lower])
    return position, Rotation.from_rotvec([0,np.deg2rad(angle),0])
