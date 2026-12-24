"""Raw-pixel ALE environment layer shared by the WM and PPO Atari drivers (CPU stepping, host side).

Protocol (Machado et al. 2018 / ALE v5): sticky actions p=.25, minimal action set, frameskip 4 with max-pool over
the last two frames, grayscale 84x84, up to 30 no-op starts, 4-frame stack, episodes capped at 108,000 emulator
frames (27,000 agent steps), no FIRE reset. The game never terminates on a life loss.

Backends
  native (default): ale_py.vector_env.AtariVectorEnv (C++ envpool port, ale_py 0.12.1).
          Autoreset is NEXT_STEP: the step after a game ends is a reset step (action ignored, reward 0, returns the
          first observation of the new game).
  gym:    gymnasium AsyncVectorEnv, one process per env, ALE/<Game>-v5(frameskip=1) + AtariPreprocessing +
          FrameStackObservation(4). Same protocol; slower; kept as a cross-check and fallback.
Observations are uint8 (N, 4, 84, 84) (oldest frame first); the device side transposes to NHWC.

Rewards: the driver trains on sign(raw reward) and logs raw full-game returns (reward_clipping=False here).
Life loss (training only, --life-loss): a lost life cuts GAE bootstrapping while the game continues.
Evaluation and episodic returns use full games.
Frame accounting: every vector step adds N agent steps; nominal frames = 4 * agent steps (200M frames = 50M agent
steps, counted per env including reset steps). Actual emulator frames (sum of positive frame_number deltas, which
excludes ALE-internal reset work) are logged alongside as a diagnostic.
"""
import time
import numpy as np

# ALE's native constructor accepts snake_case ROM keys.
GAMES = ('breakout', 'pong', 'space_invaders', 'seaquest', 'qbert', 'montezuma_revenge',
         'asterix', 'freeway')
FRAMESKIP = 4
MAX_FRAMES = 108_000


def _native(game, n, threads):
    from ale_py.vector_env import AtariVectorEnv
    from gymnasium.vector import AutoresetMode
    return AtariVectorEnv(game, n, num_threads=min(threads, n), repeat_action_probability=.25,
                         full_action_space=False, max_num_frames_per_episode=MAX_FRAMES, img_height=84, img_width=84,
                         grayscale=True, stack_num=4, frameskip=FRAMESKIP, maxpool=True, noop_max=30,
                         episodic_life=False, life_loss_info=False, reward_clipping=False, use_fire_reset=False,
                         autoreset_mode=AutoresetMode.NEXT_STEP)


def _gym(game, n):
    import gymnasium as gym, ale_py
    gym.register_envs(ale_py)
    from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

    # ALE registers v5 Gymnasium IDs in PascalCase.
    game_id = f'ALE/{game.title().replace("_", "")}-v5'

    def make():
        e = gym.make(game_id, frameskip=1, repeat_action_probability=.25, full_action_space=False,
                     max_num_frames_per_episode=MAX_FRAMES)
        e = AtariPreprocessing(e, noop_max=30, frame_skip=FRAMESKIP, screen_size=84, terminal_on_life_loss=False,
                               grayscale_obs=True, scale_obs=False)
        return FrameStackObservation(e, 4)
    from gymnasium.vector import AsyncVectorEnv, AutoresetMode
    return AsyncVectorEnv([make]*n, autoreset_mode=AutoresetMode.NEXT_STEP)


class VecAtari:
    """Thin stateful wrapper: step(actions) -> obs, clipped reward, raw reward, done, life_lost, valid.

    done[i]: the game of env i ended at this step (terminated or truncated).
    valid[i]: this step was a real transition (False for the NEXT_STEP reset step that follows a done).
    life_lost[i]: lives decreased at this step without the game ending.
    """

    def __init__(self, game, n, threads=12, seed=0, backend='native'):
        if game not in GAMES:
            raise ValueError(f'Unknown game {game!r}. Choose from {", ".join(GAMES)}.')
        self.n, self.backend = n, backend
        self.env = _native(game, n, threads) if backend == 'native' else _gym(game, n)
        self.actions = int(self.env.single_action_space.n)
        obs, info = self.env.reset(seed=seed)
        self.obs = np.asarray(obs)
        self.lives = self._lives(info)
        self.frame = self._frame(info)
        self.prev_done = np.zeros(n, bool)
        self.ret = np.zeros(n); self.length = np.zeros(n, np.int64)
        self.agent_steps = 0; self.emulator_frames = 0
        self.finished = []  # (raw return, agent-step length) of completed games, drained by the driver

    def _lives(self, info):
        return np.asarray(info['lives'] if 'lives' in info else np.zeros(self.n), np.int64)

    def _frame(self, info):
        return np.asarray(info['frame_number'], np.int64) if 'frame_number' in info else None

    @property
    def nominal_frames(self):
        return FRAMESKIP*self.agent_steps

    def step(self, actions):
        self.send(actions)
        return self.recv()

    def send(self, actions):
        """Start stepping all envs with these actions (returns at once; the native env steps on its own threads)."""
        acts = np.asarray(actions, np.int64 if self.backend == 'gym' else np.int32)
        if self.backend == 'gym': self.env.step_async(acts)
        else: self.env.send(acts)

    def recv(self):
        """Wait for the step started by send() and do the bookkeeping; same returns as step()."""
        obs, r, te, tr, info = self.env.step_wait() if self.backend == 'gym' else self.env.recv()
        r = np.asarray(r, np.float64); done = np.asarray(te) | np.asarray(tr)
        valid = ~self.prev_done
        lives = self._lives(info)
        life_lost = valid & ~done & (lives < self.lives)
        self.lives = lives
        frame = self._frame(info)
        if frame is not None and self.frame is not None:
            self.emulator_frames += int(np.where(valid, np.maximum(frame-self.frame, 0), 0).sum())
        self.frame = frame
        self.agent_steps += self.n
        self.ret += np.where(valid, r, 0.); self.length += valid
        for i in np.nonzero(done & valid)[0]:
            self.finished.append((float(self.ret[i]), int(self.length[i])))
        self.ret[done] = 0.; self.length[done] = 0
        self.prev_done = done & valid
        self.obs = np.asarray(obs)
        return self.obs, np.sign(r).astype(np.float32), r, done & valid, life_lost, valid

    def close(self):
        self.env.close()


def benchmark(game, n, threads, seconds=20., backend='native', seed=0):
    env = VecAtari(game, n, threads, seed, backend)
    rng = np.random.default_rng(seed)
    for _ in range(20): env.step(rng.integers(0, env.actions, n))
    s0, f0, t0 = env.agent_steps, env.emulator_frames, time.monotonic(); c0 = time.process_time()
    while time.monotonic()-t0 < seconds:
        env.step(rng.integers(0, env.actions, n))
    el = time.monotonic()-t0
    out = dict(game=game, backend=backend, envs=n, threads=threads if backend == 'native' else n,
               steps_per_s=(env.agent_steps-s0)/el, frames_per_s=4*(env.agent_steps-s0)/el,
               emulator_frames_per_s=(env.emulator_frames-f0)/el, main_cpu_frac=(time.process_time()-c0)/el)
    env.close()
    return out


if __name__ == '__main__':
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', default='breakout'); ap.add_argument('--envs', default='16,32,64')
    ap.add_argument('--threads', default='12'); ap.add_argument('--seconds', type=float, default=20.)
    ap.add_argument('--backend', default='native')
    a = ap.parse_args()
    for g in a.games.split(','):
        for n in map(int, a.envs.split(',')):
            for t in map(int, a.threads.split(',')):
                print(json.dumps(benchmark(g, n, t, a.seconds, a.backend)), flush=True)
