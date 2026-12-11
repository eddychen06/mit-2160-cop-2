"""Shared code for every part of the assignment."""
import os
import pickle
import random
import sys
from types import SimpleNamespace

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")  # lets MuJoCo draw videos on Colab

import gymnasium as gym
import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import time
from IPython.display import Video, display

torch.distributions.Distribution.set_default_validate_args(False)   # skips slow argument checks

torch.set_num_threads(1)  # small networks run faster on one thread


# ---------- Environment ----------

def make_cartpole(render=False):
    """The observation is [cart position, pole angle, cart velocity, pole angular velocity]."""
    return gym.make("InvertedPendulum-v5", render_mode="rgb_array" if render else None)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(policy, episodes=10):
    """Average number of steps the pole stays up. policy(obs) returns an action."""
    env = make_cartpole()
    steps = []
    for i in range(episodes):
        obs, _ = env.reset(seed=1000 + i)
        done, n = False, 0
        while not done:
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            done = terminated or truncated
            n += 1
        steps.append(n)
    return np.mean(steps)


def show_video(policy, steps=250, keep_going=False, path="cartpole.mp4"):
    """Play one episode with policy(obs), save it as an mp4 and show it.
    keep_going=True keeps simulating after the pole falls, so you can watch it drop."""
    env = make_cartpole(render=True)
    obs, _ = env.reset(seed=0)
    frames = []
    for _ in range(steps):
        frames.append(env.render())
        obs, _, terminated, truncated, _ = env.step(policy(obs))
        if (terminated or truncated) and not keep_going:
            break
    imageio.mimsave(path, frames, fps=25)  # 25 fps = real time
    return Video(path, embed=True)


# ---------- Network (Parts 2 and 4) ----------

def mlp(n_in, n_out, hidden=64):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(),
                         nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, n_out))


class ActorCritic(nn.Module):
    """The actor is pi(a | s, theta), a Gaussian over actions. The critic is v_hat(s, w)."""

    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.actor = mlp(obs_dim, act_dim, hidden)         # mean action
        self.log_std = nn.Parameter(torch.zeros(act_dim))  # exploration noise
        self.critic = mlp(obs_dim, 1, hidden)

    def policy(self, S):
        return torch.distributions.Normal(self.actor(S), self.log_std.exp())

    def log_prob(self, S, A):
        return self.policy(S).log_prob(A).sum(-1)

    def value(self, S):
        return self.critic(S).squeeze(-1)

    def act(self, obs):
        """Best action (no noise), for testing and videos."""
        with torch.no_grad():
            return self.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()


def run_episode(env, model):
    """Play one episode with noisy actions. Returns tensors S, A, R, S_next, done."""
    S, A, R, S_next, done = [], [], [], [], []
    obs, _ = env.reset()
    while True:
        with torch.no_grad():
            a = model.policy(torch.as_tensor(obs, dtype=torch.float32)).sample().numpy()
        next_obs, r, terminated, truncated, _ = env.step(np.clip(a, -3, 3))
        S.append(obs); A.append(a); R.append(r); S_next.append(next_obs); done.append(terminated)
        obs = next_obs
        if terminated or truncated:
            break
    to_tensor = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
    return to_tensor(S), to_tensor(A), to_tensor(R), to_tensor(S_next), to_tensor(done)


def run_steps(env, model, obs, n):
    """Play up to n steps with noisy actions, starting from obs. Stops early if the episode ends.
    Returns tensors S, A, R, S_next, done, the last obs, and whether the episode ended."""
    S, A, R, S_next, done = [], [], [], [], []
    ended = False
    for _ in range(n):
        with torch.no_grad():
            a = model.policy(torch.as_tensor(obs, dtype=torch.float32)).sample().numpy()
        next_obs, r, terminated, truncated, _ = env.step(np.clip(a, -3, 3))
        S.append(obs); A.append(a); R.append(r); S_next.append(next_obs); done.append(terminated)
        obs = next_obs
        if terminated or truncated:
            ended = True
            break
    to_tensor = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
    return to_tensor(S), to_tensor(A), to_tensor(R), to_tensor(S_next), to_tensor(done), obs, ended


def collect(env, model, obs, N):
    """Run the noisy policy for N steps, starting from obs. The env is reset when an episode ends.
    Returns tensors S, A, R, S_next, done, old_log_prob, end, and the last obs.
    done[t] is 1 if the episode failed at step t. end[t] is 1 if it failed or ran out of time."""
    S, A, R, S_next, done, old_log_prob, end = [], [], [], [], [], [], []
    for _ in range(N):
        with torch.no_grad():
            dist = model.policy(torch.as_tensor(obs, dtype=torch.float32))
            a = dist.sample()
        next_obs, r, terminated, truncated, _ = env.step(a.numpy())
        S.append(obs); A.append(a.numpy()); R.append(r); S_next.append(next_obs); done.append(terminated)
        old_log_prob.append(dist.log_prob(a).sum().item()); end.append(terminated or truncated)
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()
    to_tensor = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
    return [to_tensor(x) for x in (S, A, R, S_next, done, old_log_prob, end)], obs


# ---------- Plots and checkpoints ----------

def smooth(values, window=50):
    window = min(window, len(values))
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_curves(curves, ylabel, window=50):
    """curves maps each label to a list of runs. The line is the mean over runs, the band is +/- 1 std."""
    plt.figure(figsize=(7, 4))
    for label, runs in curves.items():
        runs = np.array([smooth(run, window) for run in runs])
        mean, std = runs.mean(axis=0), runs.std(axis=0)
        plt.plot(mean, label=label)
        plt.fill_between(range(len(mean)), mean - std, mean + std, alpha=0.2)
    plt.xlabel("episode")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


def plot_table(values, row_name, col_name, title):
    """Draw a 2D table as a colored grid with the numbers written in."""
    plt.figure(figsize=(5, 4))
    plt.imshow(values, cmap="coolwarm")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if not np.isnan(values[i, j]):
                plt.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center")
    plt.xlabel(col_name)
    plt.ylabel(row_name)
    plt.title(title)
    plt.colorbar()
    plt.show()


def save_checkpoint(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_checkpoint(path, default=None):
    """Returns default if the file does not exist yet."""
    if not os.path.exists(path):
        return default
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------- Humanoid (Part 4) ----------

HUMANOID_XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "humanoid.xml")


class Humanoid(gym.Wrapper):
    """MuJoCo's humanoid (humanoid.xml) with a 53-number scaled observation and your reward.
    reward_fn(body, action) returns the reward for one step, either a number or a dict of named terms
    that are added up. The action is 21 joint torques in [-1, 1].
    The episode ends after max_steps steps (one step is 0.015 s), or earlier if the torso drops below min_height meters.
    push=True gives the torso a random shove about once a second."""

    def __init__(self, reward_fn, min_height=0.0, render=False, max_steps=500, push=False, checkpoint="stand.pt"):
        view = {"render_mode": "rgb_array", "camera_name": "back"} if render else {}   # camera behind it, both legs visible
        env = gym.make("Humanoid-v5", xml_file=HUMANOID_XML, frame_skip=3, **view,
                       max_episode_steps=max_steps, healthy_z_range=(min_height, 3.0),
                       include_cinert_in_observation=False, include_cvel_in_observation=False,
                       include_qfrc_actuator_in_observation=False, include_cfrc_ext_in_observation=False)
        super().__init__(env)
        if render:                                          # cheaper shadows, so videos render about 2x faster
            env.unwrapped.model.light_castshadow[env.unwrapped.model.light("top").id] = 0
            env.unwrapped.model.vis.quality.shadowsize = 1024
        self.reward_fn, self.push = reward_fn, push
        ck = torch.load(checkpoint, weights_only=False)
        self.obs_mean, self.obs_std = ck["obs_mean"], np.sqrt(ck["obs_var"] + 1e-8)
        m = env.unwrapped.model
        self.feet = [[m.geom(f"foot{i}_{side}").id for i in (1, 2)] for side in ("left", "right")]
        self.steps = self.one_leg_steps = 0                 # counted for TrainingMonitor
        self.terms = {}                                     # summed reward terms, for TrainingMonitor
        from validation import on_one_leg
        self.on_one_leg = on_one_leg

    def foot_height(self, geoms):
        """Height of the lowest point of a foot. Each foot is two capsules."""
        d, m = self.env.unwrapped.data, self.env.unwrapped.model
        low = []
        for g in geoms:
            axis = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][1]
            low.append(d.geom_xpos[g][2] - abs(axis[2]) - m.geom_size[g][0])
        return min(low)

    def body(self):
        """Measurements for your reward. Heights are in meters. data is MuJoCo's MjData."""
        d = self.env.unwrapped.data
        pairs = d.contact.geom.tolist()
        on_floor = {b for a, b in pairs if a == 0} | {a for a, b in pairs if b == 0}   # geom 0 is the floor
        touching = [any(g in on_floor for g in geoms) for geoms in self.feet]
        return SimpleNamespace(
            data=d,
            upright=d.body("torso").xmat[8],                # 1 when the torso is vertical
            left_foot_height=self.foot_height(self.feet[0]),    # 0 on the floor
            right_foot_height=self.foot_height(self.feet[1]),
            left_touching=touching[0],
            right_touching=touching[1],
            com_xy=d.subtree_com[1][:2].copy(),             # center of mass seen from above
            left_foot_xy=d.geom_xpos[self.feet[0]][:, :2].mean(axis=0),
            right_foot_xy=d.geom_xpos[self.feet[1]][:, :2].mean(axis=0),
            speed=np.linalg.norm(d.qvel[:2]),               # torso speed along the floor
            torso_rotation_speed=np.sum(d.qvel[3:6] ** 2),  # how fast the torso rotates
            joint_speed=np.mean(d.qvel[6:] ** 2),
        )

    def scale(self, obs):
        return np.clip((obs - self.obs_mean) / self.obs_std, -10, 10).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.scale(obs), info

    def step(self, action):
        d = self.env.unwrapped.data
        d.xfrc_applied[1, :2] = 0
        if self.push and np.random.rand() < 1 / 67:
            d.xfrc_applied[1, :2] = np.random.uniform(-150, 150, 2)
        obs, _, terminated, truncated, info = self.env.step(np.clip(action, -1, 1))
        info["body"] = self.body()
        self.steps += 1
        self.one_leg_steps += self.on_one_leg(self)
        r = self.reward_fn(info["body"], action)
        if isinstance(r, dict):
            for k, v in r.items():
                self.terms[k] = self.terms.get(k, 0.0) + float(v)
            r = sum(r.values())
        return self.scale(obs), float(r), terminated, truncated, info


def load_standing_policy(path="stand.pt"):
    """The provided network that balances on two feet."""
    model = ActorCritic(obs_dim=53, act_dim=21, hidden=256)
    model.load_state_dict(torch.load(path, weights_only=False)["model"])
    return model


def humanoid_video(model, steps=500, path="humanoid.mp4", push=False, seed=0):
    env = Humanoid(lambda body, action: 0.0, render=True, max_steps=steps, push=push)
    obs, _ = env.reset(seed=seed)
    frames = []
    for t in range(steps):
        if t % 2 == 0:
            frames.append(env.render())                     # every other step, to save time
        obs, _, terminated, truncated, _ = env.step(model.act(obs))
        if terminated or truncated:
            break
    imageio.mimsave(path, frames, fps=33)  # 33 fps = real time
    return Video(path, embed=True)


class TrainingMonitor:
    """Pass as report= to train_ppo. After every iteration it redraws the training curves.
    Every video_every iterations it saves the policy to name.pt and shows a video of it (name_<steps>.mp4).
    You can stop training at any time and keep the last saved policy."""

    def __init__(self, env, video_every=25, name="run"):
        self.env, self.video_every, self.name = env, video_every, name
        self.steps, self.reward, self.length, self.one_leg = [], [], [], []
        self.terms = {}                                     # name -> mean per step, one entry per iteration
        self.start = time.time()
        self.plot = display(plt.figure(), display_id=True)
        self.video = display("The first video comes after %d iterations." % video_every, display_id=True)
        plt.close("all")

    def __call__(self, model, R, end):
        n = len(self.steps) + 1
        self.steps.append(n * len(R))
        self.reward.append(R.mean().item())
        self.length.append(len(R) / max(1, end.sum().item()))   # steps per episode in this batch
        self.one_leg.append(self.env.one_leg_steps / max(1, self.env.steps))
        for k, total in self.env.terms.items():
            curve = self.terms.setdefault(k, [np.nan] * (n - 1))
            curve.append(total / max(1, self.env.steps))
        self.env.steps = self.env.one_leg_steps = 0
        self.env.terms = {}

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.3))
        curves = [(self.reward, "reward per step"), (self.length, "episode length while training (steps)"),
                  (self.one_leg, "fraction of steps on one leg")]
        for ax, (y, label) in zip(axes, curves):
            ax.plot(self.steps, y, label="total" if self.terms else None)
            ax.set_xlabel("training steps")
            ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))   # e.g. 1e6 instead of 1000000
            ax.set_title(label)
            ax.grid(alpha=0.3)
        for k, y in self.terms.items():
            axes[0].plot(self.steps, y, label=k)
        if self.terms:
            axes[0].legend(fontsize=8)
        fig.suptitle("%d steps, %.1f min" % (self.steps[-1], (time.time() - self.start) / 60))
        fig.tight_layout()
        fig.savefig(self.name + "_curves.png")
        self.plot.update(fig)
        plt.close(fig)

        if n % self.video_every == 0:
            torch.save({"model": model.state_dict()}, self.name + ".pt")
            path = "%s_%d.mp4" % (self.name, self.steps[-1])
            self.video.update(humanoid_video(model, path=path))


# ---------------------------------------------------------------- stopwatch

_stopwatch = None


def start_stopwatch():
    """After every cell, prints how long the cell ran and the total run time of all cells so far.
    Time spent between cells is not counted. Works in Jupyter and Colab."""
    global _stopwatch
    import time
    from IPython import get_ipython
    ip = get_ipython()
    if _stopwatch:                                          # running this cell again restarts the stopwatch
        ip.events.unregister("pre_run_cell", _stopwatch.pre)
        ip.events.unregister("post_run_cell", _stopwatch.post)
    clock = SimpleNamespace(start=time.time(), total=0.0)

    def fmt(t):
        return "%d:%02d" % divmod(round(t), 60) if t < 3600 else "%d:%02d:%02d" % (t // 3600, t % 3600 // 60, t % 60)

    def pre(*args):
        clock.start = time.time()

    def post(*args):
        t = time.time() - clock.start
        clock.total += t
        print(f"[stopwatch] cell {fmt(t)}, all cells {fmt(clock.total)}")

    clock.pre, clock.post = pre, post
    ip.events.register("pre_run_cell", pre)
    ip.events.register("post_run_cell", post)
    _stopwatch = clock
