"""Tiny smoke test: one short episode per controller type, plus a few PPO steps."""
import time

import numpy as np


def main():
    import os
    import sys
    os.environ["MHRL_NO_TF"] = "1"  # TF only for UES; see mhrl/__init__.py
    sys.modules.setdefault("tensorflow", None)
    t0 = time.time()
    from .env import Episode, MHEnv
    ep = Episode("lshade", 21, 1, 20, 0, budget_factor=500, n_intervals=10)
    ep.reset()
    done = False
    while not done:
        _, _, done, info = ep.step(np.zeros(4))
    print(f"  L-SHADE on BBOB f21 (short run): log10 error {info['log_err']:.2f}")
    ep = Episode("bipop", 21, 1, 20, 0, budget_factor=500, n_intervals=10)
    ep.reset()
    done = False
    while not done:
        _, _, done, info = ep.step(np.zeros(4))
    print(f"  BIPOP-CMA-ES on BBOB f21 (short run): log10 error {info['log_err']:.2f}")

    import torch
    from sb3_contrib import RecurrentPPO
    env = MHEnv("lshade", 21, 20, budget_factor=500, n_intervals=10)
    m = RecurrentPPO("MlpLstmPolicy", env, n_steps=32, batch_size=32, n_epochs=1, device="cpu")
    m.learn(64)
    print(f"  RecurrentPPO OK (torch {torch.__version__}, CUDA available: "
          f"{torch.cuda.is_available()})")
    print(f"self-test passed in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
