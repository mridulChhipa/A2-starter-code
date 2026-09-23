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
        self.pirate_locations = [(-1, -1), (-1, -1)]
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

        # The ship is blocked only by land. Pirate regions are assumed to be disjoint and
        # non-adjacent, so any '1', '2' or '!' cell next to a pirate is in its own region.
        self.ship_cells = set('SWTF12!')
        self.pirate_cells = set('12!')

        self.regions = [[], []]

        self.bfs(self.pirate_locations[0][0], self.pirate_locations[0][1], self.regions[0])
        self.bfs(self.pirate_locations[1][0], self.pirate_locations[1][1], self.regions[1])


        with open(prob_file, 'r') as f:
            self.ps = float(f.readline().strip())

            self.p1 = [float(x) for x in f.readline().strip().split()]
            self.p2 = [float(x) for x in f.readline().strip().split()]

            self.Rs, self.Rt, self.Rf, self.Rp = [float(x) for x in f.readline().strip().split()]

            self.gamma = float(f.readline().strip())

        # Key = (S : tuple(int, int), P1 : tuple(int, int), P2 : tuple(int, int), T : tuple(tuple(int, int))) -> Value = double
        self.V = {}

    def bfs(self, x, y, region):
        """
        Perform a breadth-first search to identify the region of the pirate.

        Args:
            x: The x-coordinate of the pirate's location.
            y: The y-coordinate of the pirate's location.
            region: A set to store the cells in the pirate's region.

        Returns:
            None
        """

        visited = set()
        queue = [(x, y)]
        while queue:
            cx, cy = queue.pop(0)
            if (cx, cy) in visited:
                continue
            visited.add((cx, cy))
            region.append((cx, cy))
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.N and 0 <= ny < self.N and self.layout[nx][ny] in self.pirate_cells and (nx, ny) not in visited:
                    queue.append((nx, ny))

    def step(self, pos, d, allowed):
        x, y = pos[0] + d[0], pos[1] + d[1]
        if 0 <= x < self.N and 0 <= y < self.N and self.layout[x][y] in allowed:
            return (x, y)
        return (pos[0], pos[1])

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

        Q = []
        dirs = [(1, 0), (-1, 0), (0, -1), (0, 1)]
        for action in range(4):
            Qa = 0
            for i, ds in enumerate(dirs):
                next_S = self.step(ship_location, ds, self.ship_cells)

                for j, dp1 in enumerate(dirs):
                    next_P1 = self.step(pirate_locations[0], dp1, self.pirate_cells)

                    for k, dp2 in enumerate(dirs):
                        next_P2 = self.step(pirate_locations[1], dp2, self.pirate_cells)

                        next_T = tuple(t for t in treasure_locations if t != next_S)

                        reward = self.Rs
                        terminal = False
                        if next_S in treasure_locations:
                            reward += self.Rt
                        if next_S == next_P1 or next_S == next_P2:
                            reward += self.Rp
                            terminal = True
                        if next_S == self.F:
                            reward += self.Rf
                            terminal = True

                        # The episode ends at the fort or on a pirate, so there is no future value.
                        next_state = (next_S, next_P1, next_P2, next_T)
                        future = 0 if terminal else self.V.get(next_state, 0) * self.gamma
                        Qa += (future + reward) * (self.ps if i == action else (1.0 - self.ps) / 3) * self.p1[j] * self.p2[k]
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

        # Leave a small margin so we return before the budget is actually spent.
        deadline = monotonic() + 0.95 * time

        cells = [(i, j) for i in range(self.N) for j in range(self.N)]
        treasure_sets = [subset for r in range(len(self.treasure_locations) + 1)
                         for subset in itertools.combinations(self.treasure_locations, r)]
        states = [(S, P1, P2, T)
                  for S in cells
                  for P1 in self.regions[0]
                  for P2 in self.regions[1]
                  for T in treasure_sets]

        dirs = [(1, 0), (-1, 0), (0, -1), (0, 1)]
        CHECK_EVERY = 256

        while True:
            delta = 0.0

            for count, state in enumerate(states):
                if count % CHECK_EVERY == 0 and monotonic() >= deadline:
                    return
                
                S, P1, P2, T = state
                Q = []
                for action in range(4):
                    Qa = 0
                    for i, ds in enumerate(dirs):
                        next_S = self.step(S, ds, self.ship_cells)

                        for j, dp1 in enumerate(dirs):
                            next_P1 = self.step(P1, dp1, self.pirate_cells)

                            for k, dp2 in enumerate(dirs):
                                next_P2 = self.step(P2, dp2, self.pirate_cells)

                                next_T = tuple(t for t in T if t != next_S)

                                reward = self.Rs
                                terminal = False
                                if next_S in T:
                                    reward += self.Rt
                                if next_S == next_P1 or next_S == next_P2:
                                    reward += self.Rp
                                    terminal = True
                                if next_S == self.F:
                                    reward += self.Rf
                                    terminal = True

                                # The episode ends at the fort or on a pirate, so there is no future value.
                                next_state = (next_S, next_P1, next_P2, next_T)
                                future = 0 if terminal else self.V.get(next_state, 0) * self.gamma
                                Qa += (future + reward) * (self.ps if i == action else (1.0 - self.ps) / 3) * self.p1[j] * self.p2[k]
                    Q.append(Qa)

                best = max(Q)
                delta = max(delta, abs(best - self.V.get(state, 0)))
                self.V[state] = best

            if delta < 1e-6:
                break
