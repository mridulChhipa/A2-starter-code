import time
import numpy as np
from env import HighwayEnv, ACTION_DECREASE_SPEED

class Agent:

    def __init__(self, env: HighwayEnv, discount_factor = 0.99):
        """
        Initialize the agent.

        Args:
            env: The HighwayEnv environment. Students may use the
                 environment to access its parameters and dynamics.
        """

        self.env = env
        self.gamma = discount_factor
        self.alpha = 0.099
        self.num_states = self._or_zero(self.env.num_states)
        self.num_actions = self._or_zero(self.env.num_actions)
        self.num_lanes = self._or_zero(self.env.num_lanes)
        self.num_dist = self._or_zero(self.env.num_dist_states)
        self.num_speeds = self._or_zero(self.env.num_speed_states)

        # Q(s, a) is the expected discounted reward for taking action a in state s
        # Accessed as Q[speed, lane, d_0, ..., d_{num_lanes-1}, action]
        self.Q = np.zeros(
            (self.num_speeds, self.num_lanes)
            + (self.num_dist,) * self.num_lanes
            + (self.num_actions,)
        )


    def _or_zero(self, value):
        """Return value, or 0 if it is None."""
        return value if value is not None else 0


    def learn_policy(self, time_limit):
        """
        Learn a policy for controlling the car.

        Args:
            time_limit: Maximum time in seconds allowed for learning.

        The learned policy should be stored internally and used by
        `get_action()`.

        Returns:
            None
        """

        start = time.time()
        budget = 0.85 * time_limit
        
        eps_min = 0.15 # epsilon-greedy exploration parameter
        alpha = self.alpha

        # Train the agent to learn a policy for controlling the car.
        while time.time() - start < budget:
            progress = (time.time() - start) / budget
            eps = max(eps_min, 1.0 - progress)

            speed, lane, min_dist = self.env.reset()
            
            done = False
            while not done:
                q_s = self.Q[(speed, lane, *min_dist)]

                if np.random.rand() < eps:
                    action = np.random.randint(self.num_actions)
                else:
                    action = int(np.argmax(q_s))

                (speed, lane, min_dist), reward, done = self.env.step(action)

                target = None
                if done: 
                    target = reward
                else:
                    q_nxt = self.Q[(speed, lane, *min_dist)]
                    target = reward + self.gamma * np.max(q_nxt)

                q_s[action] = (1 - alpha) * q_s[action] + alpha * target

    
    def get_action(self, speed, lane, min_dist):
        """
        Select an action for the current state.

        Args:
            speed: Current speed of the controlled car.
            lane: Current lane of the controlled car.
            min_dist: A list where min_dist[i] represents the minimum
                distance between the controlled car and another car
                in lane i.

        Returns:
            int: An action from the following set:

                ACTION_INCREASE_SPEED = 0
                ACTION_DECREASE_SPEED = 1
                ACTION_INCREASE_LANE = 2
                ACTION_DECREASE_LANE = 3
                ACTION_NO_OP = 4
        """

        q_s = self.Q[(speed, lane, *min_dist)]

        # Unvisited state: all Q-values are still 0, so slow down as the safe default
        if not q_s.any():
            return ACTION_DECREASE_SPEED

        action = int(np.argmax(q_s))
        return action
    