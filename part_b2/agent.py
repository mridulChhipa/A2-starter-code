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
        self.alpha = 0.15
        # Exploration-function constant k in f(u, n) = u + k / n. The bonus
        # k / N(s, a) decays as a state-action pair is visited more often, so
        # rarely-tried actions stay attractive while well-known ones are exploited.
        self.explore_k = 0.5
        # Count-based (decaying) learning rate: alpha(s, a) = lr_c / (lr_c - 1 + N(s, a)).
        # With lr_c = 1 this is the classic 1 / N(s, a) sample-average rate (alpha = 1
        # on the first visit, then 1/2, 1/3, ...). Larger lr_c keeps the rate higher
        # for longer, which copes better with the moving TD targets of Q-learning.
        self.lr_c = 1.0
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

        gamma = self.gamma
        k = self.explore_k
        lr_c = self.lr_c
        Q = self.Q

        # Visit counts N(s, a), same shape as Q. These drive the exploration
        # function f(u, n) = u + k / n used for action selection (replacing the
        # epsilon-greedy rule). Unvisited pairs (n = 0) get an infinite bonus,
        # so every action is tried at least once in each state before exploiting.
        self.N = np.zeros_like(Q)
        N = self.N

        # Train the agent to learn a policy for controlling the car.
        while time.time() - start < budget:

            speed, lane, min_dist = self.env.reset()
            # Cache the Q/N views for the current state; the next state's views
            # are carried over so we index Q and N once per step instead of twice.
            q_s = Q[(speed, lane, *min_dist)]
            n_s = N[(speed, lane, *min_dist)]

            done = False
            while not done:
                # Exploration function: pick argmax_a [ Q(s,a) + k / N(s,a) ].
                # k / 0 -> +inf (warning suppressed) so unseen actions win first.
                with np.errstate(divide='ignore'):
                    action = int((q_s + k / n_s).argmax())

                (speed, lane, min_dist), reward, done = self.env.step(action)

                # Update the visit count, then set a count-based learning rate
                # that decays as this state-action pair is seen more often.
                cnt = n_s[action] + 1.0
                n_s[action] = cnt
                alpha = lr_c / (lr_c - 1.0 + cnt)

                if done:
                    target = reward
                else:
                    q_nxt = Q[(speed, lane, *min_dist)]
                    n_nxt = N[(speed, lane, *min_dist)]
                    target = reward + gamma * q_nxt.max()

                q_s[action] += alpha * (target - q_s[action])

                if not done:
                    q_s = q_nxt  # next state becomes current; no re-indexing
                    n_s = n_nxt

    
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

        return int(q_s.argmax())
    