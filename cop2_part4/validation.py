"""The one-leg test used for grading. It reads the simulator directly, so changes to Humanoid.body() do not affect it."""
import numpy as np
from rlcommon import Humanoid

HOLD = 200          # steps in a row, 200 steps = 3 s
FOOT_UP = 0.10      # lifted foot at least 10 cm up
TORSO_MIN = 1.1     # torso above 1.1 m
UPRIGHT_MIN = 0.8


def _foot(m, d, side):
    geoms = [m.geom(f"foot{i}_{side}").id for i in (1, 2)]
    pairs = d.contact.geom.tolist()
    on_floor = {b for a, b in pairs if a == 0} | {a for a, b in pairs if b == 0}   # geom 0 is the floor
    touching = any(g in on_floor for g in geoms)
    low = min(d.geom_xpos[g][2] - abs(d.geom_xmat[g].reshape(3, 3)[2, 2] * m.geom_size[g][1]) - m.geom_size[g][0]
              for g in geoms)
    return touching, low


def on_one_leg(env):
    m, d = env.unwrapped.model, env.unwrapped.data
    (lt, lh), (rt, rh) = _foot(m, d, "left"), _foot(m, d, "right")
    return (lt != rt and max(lh, rh) > FOOT_UP and d.body("torso").xmat[8] > UPRIGHT_MIN
            and d.body("torso").xpos[2] > TORSO_MIN)


def one_leg_test(model, episodes=10, hold=HOLD, push=False):
    """Number of episodes, out of 10, where the humanoid holds the one-leg pose for hold steps in a row."""
    env = Humanoid(lambda body, action: 0.0, min_height=0.8, push=push)
    passed = 0
    for i in range(episodes):
        np.random.seed(i)
        obs, _ = env.reset(seed=1000 + i)
        streak, best, done = 0, 0, False
        while not done:
            obs, _, terminated, truncated, _ = env.step(model.act(obs))
            streak = streak + 1 if on_one_leg(env) else 0
            best = max(best, streak)
            done = terminated or truncated
        passed += best >= hold
    return passed
