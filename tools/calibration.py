import numpy as np


def calibrate_pressure(observed):
    rho, speed = observed.T
    if np.ptp(speed) == 0:
        raise ValueError('Specify --pressure-scale for constant observed speeds')
    slope, jam = np.polyfit(speed, rho, 1)
    if slope >= 0 or jam <= 0:
        raise ValueError('Observations do not identify a decreasing FD. Specify --pressure-scale.')
    return float(-1 / (slope * rho.mean()))
