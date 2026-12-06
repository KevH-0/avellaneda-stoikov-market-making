class SymmetricMarketMaker:
    #A benchmark strategy that quotes bid and ask prices with a fixed half-spread around the mid-price, regardless of inventory
    def __init__(self, half_spread: float = 1.0):
        self.half_spread = half_spread

    def get_quotes(self, s: float, q: int, t: float) -> tuple[float, float]:
        #Compute symmetric bid and ask quotes around the mid-price
        bid = s - self.half_spread
        ask = s + self.half_spread
        return bid, ask