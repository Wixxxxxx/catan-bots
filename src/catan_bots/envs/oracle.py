"""Opponents' true hands, for measuring what card counting could be worth.

**Experiments only.** These features break the hidden-information contract
in `catan_bots.observation`: they read each opponent's resource hand by type
straight from catanatron's omniscient state. A policy trained on them is not
a legitimate Catan player. They exist to measure an upper bound: perfect
card counting can know at most this much, so if a policy given the true
hands plays no better, a card-counting memory is not worth building yet.

Only resource hands are exposed. Development cards by type stay hidden, since
no amount of counting reveals an unplayed card's type.

The features are appended after the regular encoding, so a policy trained
without them reads the same leading layout and can still play in an oracle
environment (see `PolicyAgent`).
"""

import numpy as np
from catanatron import Color
from catanatron.models.enums import RESOURCES
from catanatron.state import State
from catanatron.state_functions import player_key

from catan_bots.envs.encoding import MAX_PLAYERS
from catan_bots.observation import ObservationBuilder

RESOURCE_CAP = 19


class OracleHandEncoder:
    """Encode every opponent's resource hand by type from the full game state.

    The vector holds one block of five resource counts per opponent, ordered
    by seat offset (the next seat to play first), each divided by the 19
    copies of a resource in the game. Blocks for absent seats stay zero.

    Attributes:
        size: Length of the encoded vector.
    """

    size = (MAX_PLAYERS - 1) * len(RESOURCES)

    def encode(self, state: State, perspective: Color) -> np.ndarray:
        """Encode the opponents' hands as seen from one seat.

        Args:
            state: Catanatron's omniscient game state.
            perspective: The seat the observation is for.

        Returns:
            A `float32` vector of length `size` in [0, 1].
        """
        vector = np.zeros(self.size, dtype=np.float32)
        offsets = ObservationBuilder.seat_offsets(state, perspective)
        for color, offset in offsets.items():
            if offset == 0:
                continue
            start = (offset - 1) * len(RESOURCES)
            vector[start : start + len(RESOURCES)] = self._hand(state, color)
        return vector

    @staticmethod
    def _hand(state: State, color: Color) -> list[float]:
        """Read one seat's resource hand, scaled to [0, 1].

        Args:
            state: Catanatron's omniscient game state.
            color: The seat to read.

        Returns:
            Five scaled counts in `RESOURCES` order.
        """
        key = player_key(state, color)
        return [
            state.player_state[f"{key}_{resource}_IN_HAND"] / RESOURCE_CAP
            for resource in RESOURCES
        ]
