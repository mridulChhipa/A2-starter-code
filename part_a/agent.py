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

        self.n = len(self.layout)

        self.t1 = None
        self.t2 = None
        for i, row in enumerate(self.layout):
            for j, cell in enumerate(row):
                if cell == 'F':
                    self.fort = (i, j)
                if cell == 'S':
                    self.ship = (i, j)

                if cell == 'T':
                    if self.t1 is None:
                        self.t1 = (i, j)
                    else:
                        self.t2 = (i, j)

                if cell == '1':
                    self.pa = (i, j)
                if cell == '2':
                    self.pb = (i, j)
            

        with open(prob_file, 'r') as f:
            self.ps = float(f.readline().strip())

            self.p1 = [float(x) for x in f.readline().strip().split()]
            self.p2 = [float(x) for x in f.readline().strip().split()]

            self.rs, self.rt, self.rf, self.rp = [float(x) for x in f.readline().strip().split()]

            self.gamma = float(f.readline().strip())

        self.V = [[{} for _ in range(self.n)] for _ in range(self.n)]

    def expected_value(self, ship_location, pirate_locations, treasure_locations, action):
        """
        Compute the expected value of taking a specific action in the current state.

        Args:
            ship_location: Tuple (x, y) representing the current location of the ship.
            pirate_locations: List containing the locations of all pirates.
            treasure_locations: List containing the locations of all treasures.
            action: The action to evaluate (0 -> UP, 1 -> DOWN, 2 -> LEFT, 3 -> RIGHT).

        Returns:
            The expected value of taking the specified action in the current state.
        """

        x, y = ship_location
        ev = 0

        for action_taken in range(4): 
            xp, yp = self.get_position(x, y, action_taken)

            # treasure flags of the next state, a treasure is gone once the ship lands on it
            t1 = self.t1 in treasure_locations and (xp, yp) != self.t1
            t2 = self.t2 in treasure_locations and (xp, yp) != self.t2

            for move1_taken in range(4):
                for move2_taken in range(4):
                    pirate_actions = [move1_taken, move2_taken]
                    new_pirate_locations = self.get_pirate_positions(pirate_locations, pirate_actions)

                    reward = self.get_reward((xp, yp), new_pirate_locations, treasure_locations)

                    p = 1.0
                    if action_taken == action:
                        p *= self.ps
                    else:
                        p *= (1 - self.ps) / 3

                    p *= self.p1[move1_taken] * self.p2[move2_taken]

                    # hitting a pirate or reaching the fort ends the episode, so no future value
                    if (xp, yp) in new_pirate_locations or (xp, yp) == self.fort:
                        ev += p * reward
                    else:
                        ev += p * (reward + self.gamma * self.V[xp][yp].get((new_pirate_locations[0], new_pirate_locations[1], t1, t2), 0))

        return ev

    def get_position(self, x, y, action):
        """
        Get the new position after taking an action from the current position.

        Args:
            x: Current x-coordinate.
            y: Current y-coordinate.
            action: The action to take (0 -> UP, 1 -> DOWN, 2 -> LEFT, 3 -> RIGHT).
        
        Returns:
            A tuple (new_x, new_y) representing the new position after taking the action.
        """

        # Give the new position based on the action taken and ensure it is within the grid boundaries
        if action == 0:  # UP
            new_x, new_y = min(self.n - 1, x + 1), y
        elif action == 1:  # DOWN
            new_x, new_y = max(0, x - 1), y
        elif action == 2:  # LEFT
            new_x, new_y = x, max(0, y - 1)
        else:  # RIGHT
            new_x, new_y = x, min(self.n - 1, y + 1)

        # land blocks the ship, so it stays in its current cell
        if self.layout[new_x][new_y] == 'L':
            return x, y

        return new_x, new_y

    def get_pirate_positions(self, pirate_positions, actions):
        """
        Get the new position after taking an action from the current position.

        Args:
            pirate_positions: List of tuples representing the current positions of the pirates.
            actions: List of actions to take (0 -> UP, 1 -> DOWN, 2 -> LEFT, 3 -> RIGHT).
        
        Returns:
            A list of tuples (new_x, new_y) representing the new positions of the pirates after taking the action.
        """

        new_positions = []
        for i, (x, y) in enumerate(pirate_positions):
            action = actions[i]
            new_x, new_y = self.get_position(x, y, action)
            if (self.layout[new_x][new_y] != '!' and self.layout[new_x][new_y] != str(i + 1)):
                new_positions.append((x, y))  
            else:
                new_positions.append((new_x, new_y))

        return new_positions


    def get_reward(self, position, pirate_locations, treasure_locations):
        """
        Compute the reward for a given position.

        Args:
            position: Tuple (x, y) representing the position to evaluate.
            pirate_locations: List containing the locations of all pirates.
            treasure_locations: List containing the locations of all treasures.

        Returns:
            The reward for the given position based on the environment's rules.
        """

        reward = self.rs
        if position in pirate_locations:
            reward += self.rp
        if position in treasure_locations:
            reward += self.rt
        if position == self.fort:
            reward += self.rf

        return reward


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

        # Evaluate the current state for each possible action and select the best one based on the learned policy.
        Q_values = []
        for action in range(4):
            expected_value = self.expected_value(ship_location, pirate_locations, treasure_locations, action)
            Q_values.append(expected_value)

        # Select the action with the highest expected value
        return Q_values.index(max(Q_values))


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

        

        