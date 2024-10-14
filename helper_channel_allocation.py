
import numpy as np


def greedy_subband_selection(ch_coef, interference, config, snapshots, num_subnetworks, num_subbands):
    """
    Perform greedy subband selection based on SINR.

    Parameters:
        ch_coef (np.ndarray): Channel coefficient matrix.
        interference (np.ndarray): Interference values.
        config (init_parameters): Network parameters.
        snapshots (int): Number of snapshots.
        num_subnetworks (int): Number of subnetworks.
        num_subbands (int): Number of subbands.

    Returns:
        np.ndarray: A 2D array containing greedy allocation results.
    """
    greedy_allocation = np.zeros((num_subnetworks, snapshots), dtype=int)
    for snapshot in range(snapshots):
        if snapshot % 100 == 0:
            print(f"Greedy allocation: snapshot {snapshot}/{snapshots}")
        for subnetwork in range(num_subnetworks):
            SINR_per_subband = np.zeros(num_subbands)
            for subband in range(num_subbands):
                desired_signal_power = config.max_power * np.abs(ch_coef[snapshot, subband, subnetwork, subnetwork]) ** 2
                SINR_per_subband[subband] = desired_signal_power / (interference[snapshot, subnetwork, subband] + config.noise_power)

            subband = np.argmax(SINR_per_subband)
            greedy_allocation[subnetwork, snapshot] = subband
    return greedy_allocation

def random_subband_selection(num_subnetworks, snapshots, num_subbands):
    """
    Perform random subband selection.

    Parameters:
        num_subnetworks (int): Number of subnetworks.
        snapshots (int): Number of snapshots.
        num_subbands (int): Number of subbands.

    Returns:
        np.ndarray: A 2D array containing random allocation results.
    """
    return np.random.randint(0, num_subbands, size=(num_subnetworks, snapshots))
