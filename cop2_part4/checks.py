"""Quick checks for your TODO functions. You do not need to read this file."""
import hashlib

import numpy as np
import torch


def _ok(name):
    print(f"{name} tests passed")


# ---------- Part 1 ----------

# The 5-step trajectory from the by-hand exercise, already in bins.
# Each step is (state, action, reward, next_state, terminated). Actions are 0 = push left, 1 = push right.
HAND_START = np.array([[-0.6, -1.0], [-0.1, -0.5], [-0.1, -0.2],
                       [-0.1, -0.6], [-0.1, -0.1], [-0.5, -0.1],
                       [-0.1, -0.1], [-0.5, -0.1], [-1.0, -0.9]]).reshape(3, 3, 2)
HAND_STEPS = [((1, 1), 1, 0.0, (1, 0), False), ((1, 0), 0, 0.0, (0, 1), False),
              ((0, 1), 0, 0.0, (1, 2), False), ((1, 2), 0, 0.0, (2, 2), False),
              ((2, 2), 1, -1.0, (2, 2), True)]
HAND_ALPHA, HAND_GAMMA = 0.5, 0.9


# Hashes of the correct table, one per cell, so the answer is not stored here.
HAND_HASHES = ["ae9458e8841d", "5947a1357b87", "402460532413", "b524f082aae0", "e1330e859ef0",
               "948091ee36fe", "649c43b73670", "af8f05eb76b6", "6c17982d4835", "2e285c36d83d",
               "3a4845bd10be", "02f056b18e8d", "6af1b64ab564", "a3ced8b45dcc", "7837d9becf81",
               "c0c63f98e54f", "93bcc5eaccb5", "9b1cd18395eb"]


def _wrong_cells(table):
    """Flat indices of the cells that differ from the correct table (values compared to 3 decimals)."""
    table = np.asarray(table, dtype=float).reshape(-1)
    return [i for i, x in enumerate(table)
            if hashlib.sha256(f"cop2-hand-{i}-{int(round(x * 1000))}".encode()).hexdigest()[:12] != HAND_HASHES[i]]


def check_hand_table(my_table):
    wrong = _wrong_cells(my_table)
    if wrong:
        cells = [f"state ({i // 6}, {i // 2 % 3}) push {'right' if i % 2 else 'left'}" for i in wrong]
        raise AssertionError("These cells are wrong: " + ", ".join(cells))
    _ok("Hand table")


def check_failure_reward(failure_reward):
    assert failure_reward(True) == -1.0, "If the pole fell, the reward should be -1"
    assert failure_reward(False) == 0.0, "If the pole is still up, the reward should be 0"
    _ok("failure_reward")


def check_choose_action(choose_action):
    Q = np.zeros((1, 5))
    Q[0] = [0, 0, 5, 0, 0]
    assert choose_action(Q, (0,), eps=0.0) == 2, "With eps = 0 you should always pick the best action"
    picks = {int(choose_action(Q, (0,), eps=1.0)) for _ in range(300)}
    assert picks == {0, 1, 2, 3, 4}, "With eps = 1 every action should come up sometimes"
    _ok("choose_action")


def check_q_update(q_update):
    Q = HAND_START.copy()
    for s, a, r, s_next, terminated in HAND_STEPS:
        q_update(Q, s, a, r, s_next, terminated, HAND_ALPHA, HAND_GAMMA)
    assert not _wrong_cells(Q), "Running q_update on the hand trajectory does not give the right table"
    _ok("q_update")


def check_epsilon(epsilon):
    assert epsilon(0) == 1.0, "epsilon should start at 1.0"
    assert epsilon(100) < epsilon(10) < 1.0, "epsilon should shrink every episode"
    assert epsilon(100000) == 0.01, "epsilon should never go below 0.01"
    _ok("epsilon")


# ---------- Part 2 ----------

def check_compute_returns(compute_returns):
    G = compute_returns(torch.tensor([1.0, 1.0, 1.0]), 0.5)
    assert torch.allclose(G, torch.tensor([1.75, 1.5, 1.0])), "With R = [1, 1, 1] and gamma = 0.5, G should be [1.75, 1.5, 1.0]"
    _ok("compute_returns")


def check_td_target(td_target):
    target = td_target(torch.tensor([1.0, 1.0]), torch.tensor([2.0, 2.0]), torch.tensor([0.0, 1.0]), 0.5)
    assert torch.allclose(target, torch.tensor([2.0, 1.0])), "The target should be R + gamma * v_next, and just R where done is 1"
    _ok("td_target")


def check_advantage(advantage):
    G, v, target = torch.tensor([3.0]), torch.tensor([1.0]), torch.tensor([2.5])
    assert advantage("reinforce", G, v, target) == 3.0, "REINFORCE should use G"
    assert advantage("baseline", G, v, target) == 2.0, "The baseline version should use G - v"
    assert advantage("actor_critic", G, v, target) == 1.5, "Actor-critic should use target - v"
    _ok("advantage")


def check_losses(actor_loss, critic_loss):
    assert actor_loss(torch.tensor([-1.0, -2.0]), torch.tensor([1.0, 1.0])) == 1.5, "Check the minus sign and the mean in actor_loss"
    assert critic_loss(torch.tensor([1.0, 1.0]), torch.tensor([3.0, 1.0])) == 2.0, "critic_loss should be the mean of (target - v) squared"
    _ok("actor_loss")
    _ok("critic_loss")


# ---------- Part 4 ----------

def check_advantage4(advantage):
    A_hat = advantage(torch.tensor([1.0, 1.0]), torch.tensor([2.0, 2.0]), torch.tensor([4.0, 4.0]),
                      torch.tensor([0.0, 1.0]), 0.5)
    assert torch.allclose(A_hat, torch.tensor([1.0, -1.0])), "A_hat should be R + gamma * v_next * (1 - done) - v"
    _ok("advantage")


def check_ratio(ratio):
    zeta = ratio(torch.tensor([0.0, -1.0]), torch.tensor([0.0, 0.0]))
    assert torch.allclose(zeta, torch.tensor([1.0, float(np.exp(-1.0))])), "zeta should be exp(log_prob - old_log_prob)"
    _ok("ratio")


def check_clipped_loss(clipped_loss):
    zeta, A_hat = torch.tensor([1.5, 0.5, 1.5, 0.5]), torch.tensor([1.0, 1.0, -1.0, -1.0])
    loss = clipped_loss(zeta, A_hat, 0.2)
    # per step min terms are 1.2, 0.5, -1.5, -0.8
    assert torch.isclose(loss, torch.tensor(0.15)), "Check the clip range, the min, the minus sign and the mean"
    _ok("clipped_loss")


def check_value_loss(value_loss):
    assert value_loss(torch.tensor([1.0, 1.0]), torch.tensor([3.0, 1.0])) == 2.0, "value_loss should be the mean of (target - v) squared"
    _ok("value_loss")
