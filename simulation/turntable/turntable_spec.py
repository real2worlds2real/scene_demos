"""World-frame dimensions shared by the native rig and its visual asset."""
import numpy as np

HINGE = np.array([.323, .0, .084])
BODY_CENTER = np.array([.525, 0., .041])
BODY_SIZE = (.416,.43,.072)
LID_DEPTH, LID_WIDTH, LID_HEIGHT = .412,.426,.060
KNOB = np.array([.369,0.,.072])
RECORD = np.array([.521,-.040,.096])
LID_LIMIT = -72.
LID_MASS = .465
GRIP_TIP = .104
DURATION = 18.0


def smooth(value):
    x=float(np.clip(value,0,1))
    return x*x*x*(10+x*(-15+x*6))


def target_angle(t):
    return -67.8 * smooth((t-3.03)/3.67) * (1. - smooth((t-10.45)/3.8))
