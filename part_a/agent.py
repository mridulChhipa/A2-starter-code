import itertools
from time import monotonic


class Agent:

    def __init__(self, layout_file, prob_file):
        """
        Initialize the agent.

        Args:
            layout_file: Path to the grid layout file.
            prob_file: Path to the file containing environment probabilities.

        You may use this function to:
            - Read and store the grid layout.
            - Read and store transition probabilities.
            - Identify important locations such as the fort.
            - Construct the state space and transition model.
            - Initialize any data structures required for learning.
        """

        with open(layout_file, 'r') as f:
            self.layout = [line.strip() for line in f.readlines()]

        self.N = len(self.layout)

        self.treasure_locations = []
        self.pirate_locations = [None, None]
        for i, row in enumerate(self.layout):
            for j, cell in enumerate(row):
                if cell == 'F':
                    self.F = (i, j)
                if cell == 'S':
                    self.S = (i, j)

                if cell == 'T':
                    self.treasure_locations.append((i, j))

                if cell == '1':
                    self.pirate_locations[0] = (i, j)
                if cell == '2':
                    self.pirate_locations[1] = (i, j)


        with open(prob_file, 'r') as f:
            self.ps = float(f.readline().strip())

            self.p1 = [float(x) for x in f.readline().strip().split()]
            self.p2 = [float(x) for x in f.readline().strip().split()]

            self.Rs, self.Rt, self.Rf, self.Rp = [float(x) for x in f.readline().strip().split()]

            self.gamma = float(f.readline().strip())

        # Key = (S : tuple(int, int), P1 : tuple(int, int), P2 : tuple(int, int), T : list[tuple(int, int)]) -> Value = double
        self.V = {}


    def get_action(self, ship_location, pirate_locations, treasure_locations) -> int:
        """
        Choose an action for the current state.

        Args:
            ship_location: Tuple (x, y) representing the current
                location of the ship.

            pirate_locations: List containing the locations of all
                pirates. There can be at most 2 pirates.

            treasure_locations: List containing the locations of all
                treasures. There can be at most 2 treasures.

        Returns:
            An integer representing the selected action:

                0 -> UP
                1 -> DOWN
                2 -> LEFT
                3 -> RIGHT

        Note:
            This function may be called multiple times after
            `learn_policy()` has been executed.
        """

        # TODO

        Q = []
        dirs = [(1, 0), (-1, 0), (0, -1), (0, 1)]
        for action in range(4):
            Qa = 0
            for i, (dx, dy) in enumerate(dirs):
                next_S = (min(self.N - 1, max(0, ship_location[0] + dx)), min(self.N - 1, max(0, ship_location[1] + dy)))

                for j, (dp1x, dp1y) in enumerate(dirs):
                    next_P1 = (min(self.N - 1, max(0, pirate_locations[0][0] + dp1x)), min(self.N - 1, max(0, pirate_locations[0][1] + dp1y)))

                    for k, (dp2x, dp2y) in enumerate(dirs):
                        next_P2 = (min(self.N - 1, max(0, pirate_locations[1][0] + dp2x)), min(self.N - 1, max(0, pirate_locations[1][1] + dp2y)))

                        next_T = tuple(t for t in treasure_locations if t != next_S)

                        reward = self.Rs
                        if next_S in treasure_locations:
                            reward += self.Rt
                        if next_S == next_P1 or next_S == next_P2:
                            reward += self.Rp
                        if next_S == self.F:
                            reward += self.Rf


                        next_state = (next_S, next_P1, next_P2, next_T)
                        Qa += (self.V.get(next_state, 0) * self.gamma + reward) * (self.ps if i == action else (1.0 - self.ps) / 3) * self.p1[i] * self.p2[j]
            Q.append(Qa)

        return Q.index(max(Q))


    def learn_policy(self, time):
        """
        Learn a policy for navigating the Treasure Hunt environment.

        Args:
            time: Maximum time (in seconds) allowed for learning.

        The learned policy should be stored internally by the agent
        and subsequently used by `get_action()`.

        Returns:
            None
        """

        # TODO

        # Leave a small margin so we return before the budget is actually spent.
        deadline = monotonic() + 0.95 * time

        cells = [(i, j) for i in range(self.N) for j in range(self.N)]
        treasure_sets = [subset for r in range(len(self.treasure_locations) + 1)
                         for subset in itertools.combinations(self.treasure_locations, r)]
        states = [(S, P1, P2, T)
                  for S in cells
                  for P1 in cells
                  for P2 in cells
                  for T in treasure_sets]

        dirs = [(1, 0), (-1, 0), (0, -1), (0, 1)]
        CHECK_EVERY = 256

        # The state space is far too large for a synchronous sweep to finish
        # within any realistic budget, so update V in place (asynchronous value
        # iteration) and resume from where the previous pass stopped. That way
        # every state we do process is real progress, not work thrown away.
        cursor = 0
        delta = 0.0
        processed = 0

        while True:
            if processed % CHECK_EVERY == 0 and monotonic() >= deadline:
                break

            if cursor == 0:
                # Starting a fresh pass over the whole state space.
                if processed > 0 and delta < 1e-6:
                    break
                delta = 0.0

            state = states[cursor]
            cursor = (cursor + 1) % len(states)
            processed += 1

            S, P1, P2, T = state
            Q = []
            for action in range(4):
                Qa = 0
                for i, (dx, dy) in enumerate(dirs):
                    next_S = (min(self.N - 1, max(0, S[0] + dx)), min(self.N - 1, max(0, S[1] + dy)))

                    for j, (dp1x, dp1y) in enumerate(dirs):
                        next_P1 = (min(self.N - 1, max(0, P1[0] + dp1x)), min(self.N - 1, max(0, P1[1] + dp1y)))

                        for k, (dp2x, dp2y) in enumerate(dirs):
                            next_P2 = (min(self.N - 1, max(0, P2[0] + dp2x)), min(self.N - 1, max(0, P2[1] + dp2y)))

                            next_T = tuple(t for t in T if t != next_S)

                            reward = self.Rs
                            if next_S in T:
                                reward += self.Rt
                            if next_S == next_P1 or next_S == next_P2:
                                reward += self.Rp
                            if next_S == self.F:
                                reward += self.Rf

                            next_state = (next_S, next_P1, next_P2, next_T)
                            Qa += (self.V.get(next_state, 0) * self.gamma + reward) * (self.ps if i == action else (1.0 - self.ps) / 3) * self.p1[i] * self.p2[j]
                Q.append(Qa)

            best = max(Q)
            delta = max(delta, abs(best - self.V.get(state, 0)))
            self.V[state] = best

