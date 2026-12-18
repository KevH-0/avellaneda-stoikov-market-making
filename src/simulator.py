import numpy as np
from pathlib import Path

class MarketSimulator:
    #Discrete-time limit order book simulator following Avellaneda & Stoikov (initial value came from the paper, but can be adjusted)
    def __init__(
        self, 
        s0: float = 100.0, 
        T: float = 1.0, 
        dt: float = 0.005, 
        sigma: float = 2.0, 
        k: float = 1.5, 
        A: float = 140.0,
        diffusion: str = "binomial",
    ):
        if diffusion not in ("binomial", "gaussian"):
            raise ValueError("diffusion must be 'binomial' or 'gaussian'")
        self.s0 = s0  #Initial mid-price
        self.T = T    #Terminal Horizon
        self.dt = dt  #Discrete time step size
        self.sigma = sigma  #Volatility of the mid-price process
        self.k = k    #Order book liquidity density parameter
        self.A = A    #Baseline order arrival intensity at zero distance
        self.n_steps = int(round(T / dt))  #Number of discrete time steps
        self.diffusion = diffusion

    def run_single_path(self, strategy, seed: int = 42) -> dict:
        # Random number generator for reproducibility
        rng = np.random.default_rng(seed)

        # Initialize numpy arrays to store simulation results
        times = np.linspace(0.0, self.T, self.n_steps + 1)
        mid_prices = np.zeros(self.n_steps + 1)
        reservation_prices = np.zeros(self.n_steps)
        bids = np.zeros(self.n_steps)
        asks = np.zeros(self.n_steps)
        inventories = np.zeros(self.n_steps + 1, dtype=int)
        pnls = np.zeros(self.n_steps + 1)

        # Set initial variables at t = 0
        s = self.s0
        q = 0
        cash = 0.0
        mid_prices[0] = s
        vol_step = self.sigma * np.sqrt(self.dt)

        for step in range(self.n_steps):
            t = times[step]

            # 1. Query the strategy for bid and ask quotes
            bid, ask = strategy.get_quotes(s, q, t)
            bids[step] = bid
            asks[step] = ask
            reservation_prices[step] = strategy.reservation_price(s, q, t)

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
            if self.diffusion == "binomial":
                s += vol_step * (1.0 if rng.random() < 0.5 else -1)
            elif self.diffusion == "gaussian":
                s += vol_step * rng.normal()

            # 6. Record state variables and mark-to-market wealth
            mid_prices[step + 1] = s
            inventories[step + 1] = q
            pnls[step + 1] = cash + q * s

        return {
            "times": times, 
            "mid_prices": mid_prices,
            "reservation_prices": reservation_prices,
            "bids": bids,
            "asks": asks,
            "inventories": inventories,
            "pnls": pnls
        }

    def run_many_path(self, strategy, n_paths: int = 1000, base_seed: int = 0) -> dict:
        # run n_paths independent paths with seeds base_seed, base_seed + 1, ...
        final_pnl = np.zeros(n_paths)
        final_q = np.zeros(n_paths, dtype=int)
        for i in range(n_paths):
            res = self.run_single_path(strategy, seed = base_seed + i)
            final_pnl[i] = res["pnls"][-1]
            final_q[i] = res["inventories"][-1]
        return {"final_pnl": final_pnl, "final_q": final_q}

def plot_single_path(
    res: dict,
    title: str = "Market Simulation - Single Path",
    save_path: str = "results/single_path.png",
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    required_keys = {"times", "mid_prices", "reservation_prices", "bids", "asks", "inventories", "pnls"}
    missing_keys = required_keys.difference(res)
    if missing_keys:
        raise KeyError(f"Missing simulation result keys: {sorted(missing_keys)}")

    times = np.asarray(res["times"])
    quote_times = times[:-1]

    fig, (price_ax, inventory_ax, pnl_ax) = plt.subplots(
        3, 1, figsize=(12, 8), sharex=True
    )

    # 1. Mid-price & Quotes
    price_ax.plot(times, res["mid_prices"], label="Mid-price ($S_t$)", color="black", lw=1.2)
    price_ax.plot(quote_times, res["reservation_prices"], label="Reservation-price ($r_t$)", color="green", lw=1.0)
    price_ax.plot(quote_times, res["asks"], label="Ask ($p^a$)", color="red", ls="--", lw=0.9, alpha=0.75)
    price_ax.plot(quote_times, res["bids"], label="Bid ($p^b$)", color="blue", ls="--", lw=0.9, alpha=0.75)
    price_ax.set_title(title)
    price_ax.set_ylabel("Price")
    price_ax.legend(loc="upper left")

    # 2. Inventory
    inventory_ax.step(times, res["inventories"], where="post", label="Inventory ($q_t$)", color="purple")
    inventory_ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    inventory_ax.set_ylabel("Inventory")
    inventory_ax.legend(loc="upper left")

    # 3. Mark-to-Market PnL
    pnl_ax.plot(times, res["pnls"], label="PnL ($X_t + q_t S_t$)", color="darkgreen")
    pnl_ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    pnl_ax.set_xlabel("Time ($t$)")
    pnl_ax.set_ylabel("PnL")
    pnl_ax.legend(loc="upper left")

    for ax in (price_ax, inventory_ax, pnl_ax):
        ax.grid(True, alpha=0.25)

    fig.tight_layout()

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    from src.model import SymmetricMarketMaker, AvellanedaStoikovMarketMaker


    sim = MarketSimulator(s0=100.0, T=1.0, dt=0.005, sigma=2.0, k=1.5, A=140.0, diffusion="binomial")
    strategy = SymmetricMarketMaker(gamma=0.1, k=1.5)
    res = sim.run_single_path(strategy=strategy, seed=42)

    print(f"Half-Spread     : {strategy.half_spread:.4f}")
    print(f"Final Mid-Price : {res['mid_prices'][-1]:.2f}")
    print(f"Final Inventory : {res['inventories'][-1]}")
    print(f"Final PnL       : {res['pnls'][-1]:.2f}")

    plot_single_path(res)