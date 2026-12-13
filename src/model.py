import math

def spread(
    gamma: float, 
    k: float, 
    sigma: float = 0.0, 
    tau: float = 0.0,
) -> float:
    return gamma * sigma**2 * tau + (2.0/gamma) * math.log(1.0 + gamma/k)

class SymmetricMarketMaker:
    #A benchmark strategy that quotes bid and ask prices with a fixed half-spread around the mid-price, regardless of inventory
    def __init__(self, gamma: float = 0.1, k: float = 1.5):
        self.gamma = gamma
        self.k = k
        self.half_spread = spread(gamma=gamma, k=k, tau=0.0) / 2.0

    def get_quotes(self, s: float, q: int, t: float) -> tuple[float, float]:
        return s - self.half_spread, s + self.half_spread