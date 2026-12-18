import math

def spread(gamma: float, k: float, sigma: float = 0.0, tau: float = 0.0) -> float:
    return gamma * sigma**2 * tau + (2.0/gamma) * math.log(1.0 + gamma/k)

class SymmetricMarketMaker:
    # A benchmark strategy that quotes around the mid-price, regardless of inventory
    def __init__(self, gamma: float = 0.1, k: float = 1.5):
        self.gamma = gamma
        self.k = k
        self.half_spread = spread(gamma=gamma, k=k, tau=0.0) / 2.0

    def reservation_price(self, s: float, q: int, t: float) -> float:
        return s

    def get_quotes(self, s: float, q: int, t: float) -> tuple[float, float]:
        return s - self.half_spread, s + self.half_spread

class AvellanedaStoikovMarketMaker:
    # Inventory-based strategy that quotes around the reservation price (Eq. 3.17, 3.18)
    def __init__(self, gamma: float = 0.1, k: float = 1.5, sigma: float = 2.0, T: float = 1.0):
        self.gamma = gamma
        self.k = k
        self.sigma = sigma
        self.T = T

    def reservation_price(self, s: float, q: int, t: float) -> float:
        return s - q * self.gamma * self.sigma**2 * (self.T - t)

    def get_quotes(self, s: float, q: int, t: float) -> tuple[float, float]:
        r = self.reservation_price(s, q, t)
        half_spread = spread(self.gamma, self.k, self.sigma, self.T - t) / 2.0
        return r - half_spread, r + half_spread