import numpy as np
import matplotlib.pyplot as plt

class MarketSimulator:
    #Discrete-time limit order book simulator following Avellaneda & Stoikov (initial value came from the paper, but can be adjusted)
    def __init__(self, s0: float = 100.0, T: float = 1.0, dt: float = 0.005, sigma: float = 2.0, k: float = 1.5, A: float = 140.0):
        self.s0 = s0  #Initial mid-price
        self.T = T    #Terminal Horizon
        self.dt = dt  #Discrete time step size
        self.sigma = sigma  #Volatility of the mid-price process
        self.k = k    #Order book liquidity density parameter
        self.A = A    #Baseline order arrival intensity at zero distance
        self.n_steps = int(round(T / dt))  #Number of discrete time steps

    def simulate(self, strategy, seed: int = 42) -> dict:
        # Random number generator for reproducibility
        rng = np.random.default_rng(seed)

        # Initialize numpy arrays to store simulation results
        times = np.linspace(0.0, self.T, self.n_steps + 1)
        mid_prices = np.zeros(self.n_steps + 1)
        bids = np.zeros(self.n_steps)
        asks = np.zeros(self.n_steps)
        inventories = np.zeros(self.n_steps + 1, dtype=int)
        pnls = np.zeros(self.n_steps + 1)

        # Set initial variables at t = 0
        s = self.s0
        q = 0
        cash = 0.0
        mid_prices[0] = s

        for step in range(self.n_steps):
            t = times[step]

            # 1. Query the strategy for bid and ask quotes
            bid, ask = strategy.get_quotes(s, q, t)
            bids[step] = bid
            asks[step] = ask

            # 2. Compute quote distances from mid-price
            delta_b = max(0.0, s - bid)
            delta_a = max(0.0, ask - s)

            # 3. Approximate Poisson arrival probabilities over dt
            prob_b = min(1.0, self.A * np.exp(-self.k * delta_b) * self.dt)
            prob_a = min(1.0, self.A * np.exp(-self.k * delta_a) * self.dt)

            # 4. Simulate market order hitting(buy)/lifting(sell) our quote
            if prob_b > rng.random():
                q += 1
                cash -= bid
            if prob_a > rng.random():
                q -= 1
                cash += ask

            # 5. Update mid-price
            s = s + self.sigma * np.sqrt(self.dt) * rng.standard_normal()

            # 6. Record state variables and mark-to-market wealth
            mid_prices[step + 1] = s
            inventories[step + 1] = q
            pnls[step + 1] = cash + q * s

        return {
            "times": times, 
            "mid_prices": mid_prices,
            "bids": bids,
            "asks": asks,
            "inventories": inventories,
            "pnls": pnls
        }

