import numpy as np
import torch
import source

from ... import rl
from ...simulators import go_env


def encode_observations(boards):
    """Pack board labels, signed komi and capture difference into three planes.

    Komi is divided by ``NUM_POINTS + KOMI`` and captures by ``NUM_POINTS``.
    Plain boards, such as the imitation data, have zero-valued extra planes.
    """
    board_values = torch.as_tensor(np.stack([np.asarray(board) for board in boards])).float()
    features = torch.tensor(
        [[getattr(board, "komi", 0.0) / (go_env.NUM_POINTS + go_env.KOMI),
          getattr(board, "capture_difference", 0) / go_env.NUM_POINTS]
         for board in boards],
        dtype=torch.float32,
    )
    planes = features[:, :, None, None].expand(-1, -1, go_env.BOARD_SIZE, go_env.BOARD_SIZE)
    return torch.cat([board_values[:, None], planes], dim=1)

def choose_action(policy, board, T=0):
    """Choose a legal action of ``policy`` for one ``(9, 9)`` board.

    The plan:
    - infers the policy
    - masks illegal moves
    - samples from resulting logits (should use rl.utils.sample_action)

    Parameters
    ----------
    policy : torch.nn.Module
        Maps a board to the logits of all actions.
    board : numpy.ndarray
        Board of shape ``(9, 9)`` from the point of view of the player to move.
    T : float
        Temperature of the choice, see ``rl.utils.sample_action``. ``T = 0``
        always takes the most likely action.

    Returns
    -------
    int
        Index of the chosen action.
    """
    parameter = next(policy.parameters(), None)
    if parameter is None:
        parameter = next(policy.buffers(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    policy.eval()
    with torch.no_grad():
        inputs = encode_observations([board]).to(device)
        logits = policy(inputs)[0]
        legal = torch.as_tensor(go_env.legal_mask(board), dtype=torch.bool,
                                device=logits.device)
        logits = logits.masked_fill(~legal, -torch.inf)
        return rl.utils.sample_action(logits, T=T)
