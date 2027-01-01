"""Run the model over one log."""

import torch
from torch.utils.data import DataLoader

from ..data import LogWindows, collate_windows
from ..model import Checkpoint
from ..scene import Scene
from .scores import PredicateScores, StepScores


@torch.no_grad()
def score_log(
    checkpoint: Checkpoint,
    scene: Scene,
    device: torch.device | str = "cpu",
    batch_size: int = 16,
    num_workers: int = 0,
) -> PredicateScores:
    """Scores of all eight predicates every 0.5 s."""
    model = checkpoint.model.to(device).eval()
    windows = LogWindows(scene)
    loader = DataLoader(windows, batch_size, num_workers=num_workers, collate_fn=list)
    steps = []
    for items in loader:
        logits = model(collate_windows(items).to(device))
        agent, pair = logits.agent.sigmoid().cpu().numpy(), logits.pair.sigmoid().cpu().numpy()
        for row, window in enumerate(items):
            n = len(window.agent_index)
            pair_scores = pair[row, :n, :n].copy()
            pair_scores[range(n), range(n)] = 0.0
            step = int(windows.steps[len(steps)])
            scores = StepScores(
                step, window.agent_index.numpy(), agent[row, :n].copy(), pair_scores
            )
            steps.append(scores)
    tracks = scene.tracks
    return PredicateScores(
        scene.log_id, tracks.ids, tracks.timestamps_ns, steps,
        checkpoint.fingerprint, tracks.fingerprint(),
    )  # fmt: skip
