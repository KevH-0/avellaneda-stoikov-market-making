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
