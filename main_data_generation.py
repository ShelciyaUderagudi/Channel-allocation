import numpy as np
import subnetwork_generate
import matplotlib.pyplot as plt
import time

# Parameters updated to calculate for individual devices
class init_parameters:
    def __init__(self, rng):
        # Initialization of network parameters
        self.num_of_subnetworks = 60
        self.num_devices_per_subnetwork = 2
        self.total_devices = self.num_of_subnetworks * self.num_devices_per_subnetwork  # Total devices
        self.n_subchannel = 4
        self.deploy_length = 100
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
        # Add a threshold parameter for interference in CGC graph construction
        self.interference_threshold = 0.3  # Threshold to consider when devices interfere

#def calculate_interference(ch_coef, config, snapshots, total_num_devices, num_subbands):
    """
    Calculate the interference for each device.

    Parameters:
        ch_coef (np.ndarray): Channel coefficient matrix with dimensions (snapshots, num_subbands, num_devices, num_devices).
        config (init_parameters): Network parameters.
        snapshots (int): Number of snapshots.
        total_num_devices (int): Total number of devices.
        num_subbands (int): Number of subbands.

    Returns:
        np.ndarray: A 3D array containing interference values for each device on each subband and snapshot.
    """
#    interference = np.zeros((snapshots, total_num_devices, num_subbands))
#    for snapshot in range(snapshots):
#        for device in range(total_num_devices):
#            for subband in range(num_subbands):
#                # Sum interference from all other devices on the same subband
#                interference[snapshot, device, subband] = np.sum(
#                    [config.max_power * np.abs(ch_coef[snapshot, subband, other_device, device]) ** 2
#                     for other_device in range(total_num_devices) if other_device != device]
#                )
                
    # Optionally: Apply interference threshold for CGC graph construction
#    config.interference_threshold = 1e-14
#    interference[interference < config.interference_threshold] = 0
  # Zero out low interference for CGC

#    return interference

def calculate_interference(ch_coef, config, snapshots, total_num_devices, num_subbands):

    interference = np.zeros((snapshots, total_num_devices, total_num_devices, num_subbands))
    
    for s in range(snapshots):
        for i in range(total_num_devices):
            for j in range(total_num_devices):
                if i != j:
                    for k in range(num_subbands):
                        val = config.max_power * np.abs(ch_coef[s, k, i, j]) ** 2
                        interference[s, i, j, k] = val
                        if val > 1e-8:  # print only significant values to reduce output
                            print(f"Interference at s={s}, i={i}, j={j}, k={k}: {val}")

                        
    return interference
