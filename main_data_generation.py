import numpy as np
import subnetwork_generate
import matplotlib.pyplot as plt
import time

class init_parameters:
    def __init__(self, rng):
        # Initialization of network parameters
        self.num_of_subnetworks = 40
        self.num_devices_per_subnetwork = 8
        self.n_subchannel = 6
        self.deploy_length = 40
        self.subnet_radius = 1.2
        self.minD = 0.8
        self.minDistance = 2 * self.subnet_radius
        self.rng_value = np.random.RandomState(rng)
        self.bandwidth = 100e6
        self.ch_bandwidth = self.bandwidth / self.n_subchannel
        self.fc = 6e9
        self.lambdA = 3e8 / self.fc
        self.clutType = 'dense'
        self.clutSize = 2.0
        self.clutDens = 0.7
        self.shadStd = 9.0
        self.max_power = 0.5
        self.no_dbm = -174
        self.noise_figure_db = 5
        self.noise_power = 10 ** ((self.no_dbm + self.noise_figure_db + 10 * np.log10(self.ch_bandwidth)) / 10)
        self.mapXPoints = np.linspace(0, self.deploy_length, num=401, endpoint=True)
        self.mapYPoints = np.linspace(0, self.deploy_length, num=401, endpoint=True)
        self.correlationDistance = 5

def calculate_interference(ch_coef, config, snapshots, num_subnetworks, num_subbands):
    """
    Calculate the interference for each snapshot and subnetwork.

    Parameters:
        ch_coef (np.ndarray): Channel coefficient matrix.
        config (init_parameters): Network parameters.
        snapshots (int): Number of snapshots.
        num_subnetworks (int): Number of subnetworks.
        num_subbands (int): Number of subbands.

    Returns:
        np.ndarray: A 3D array containing interference values.
    """
    interference = np.zeros((snapshots, num_subnetworks, num_subbands))
    for snapshot in range(snapshots):
        if snapshot % 100 == 0:
            print(f"Processing snapshot {snapshot}/{snapshots}")
        for subnetwork in range(num_subnetworks):
            for subband in range(num_subbands):
                interference[snapshot, subnetwork, subband] = np.sum(
                    [config.max_power * np.abs(ch_coef[snapshot, subband, i, subnetwork]) ** 2
                     for i in range(num_subnetworks) if i != subnetwork]
                )
    return interference

