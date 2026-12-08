"""Memory Maze offline stores as TBPTT streams for the DreamerV3 world model (same batches as drawercube.streams).

Train on every episode of the training store; monitor on fixed windows of the separate evaluation store (the
official 1k eval episodes = new mazes), so no training episode is held out.
"""
from drawercube.streams import EpisodeStreams, HoldoutWindows, _Store


def memmaze_streams(zarr_path, eval_path, batch_size=32, window=48, seed=0, holdout_episodes=32):
    n_eval = len(_Store(eval_path).ends)
    return (EpisodeStreams(zarr_path, batch_size, window, holdout_last=0, seed=seed),
            HoldoutWindows(eval_path, window, holdout_last=n_eval, n_episodes=holdout_episodes))
