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

# Main execution
snapshots = 200
config = init_parameters(0)

print('#### Generating subnetwork ####')
start_time = time.time()
ch_coef, Location, device_locations = subnetwork_generate.generate_samples(config, snapshots)
print(f"Subnetwork generation complete in {time.time() - start_time:.2f} seconds.")

# Save Channel and Location data for reuse
np.save('Channel_matrix_gain.npy', ch_coef)
np.save('Location_mat.npy', Location)

# Load Channel Matrix and Location data
ch_coef = np.load('Channel_matrix_gain.npy')
Location = np.load('Location_mat.npy')

# Get the number of subnetworks and subbands
num_subnetworks = config.num_of_subnetworks
num_subbands = config.n_subchannel

# Calculate interference
print('#### Calculating interference ####')
interference = calculate_interference(ch_coef, config, snapshots, num_subnetworks, num_subbands)
print("Interference calculation complete.")

# Greedy subband selection
print('#### Starting greedy allocation ####')
greedy_allocation = greedy_subband_selection(ch_coef, interference, config, snapshots, num_subnetworks, num_subbands)
print("Greedy allocation complete.")

# Random subband selection for comparison
print('#### Starting random allocation ####')
random_allocation = random_subband_selection(num_subnetworks, snapshots, num_subbands)
print("Random allocation complete.")

# Calculate SINR for each allocation method (Greedy and Random)
print('#### Calculating SINR ####')
SINR_greedy = np.zeros((snapshots, num_subnetworks))
SINR_random = np.zeros((snapshots, num_subnetworks))

for snapshot in range(snapshots):
    for subnetwork in range(num_subnetworks):
        # Calculate SINR for greedy allocation
        greedy_subband = greedy_allocation[subnetwork, snapshot]
        desired_signal_power = config.max_power * np.abs(ch_coef[snapshot, greedy_subband, subnetwork, subnetwork]) ** 2
        SINR_greedy[snapshot, subnetwork] = desired_signal_power / (interference[snapshot, subnetwork, greedy_subband] + config.noise_power)

        # Calculate SINR for random allocation
        random_subband = random_allocation[subnetwork, snapshot]
        desired_signal_power = config.max_power * np.abs(ch_coef[snapshot, random_subband, subnetwork, subnetwork]) ** 2
        SINR_random[snapshot, subnetwork] = desired_signal_power / (interference[snapshot, subnetwork, random_subband] + config.noise_power)

print("SINR calculation complete.")

# Convert SINR values to dB for comparison
sinr_random = 10 * np.log10(SINR_random.flatten())
sinr_greedy = 10 * np.log10(SINR_greedy.flatten())

# Convert SINR from dB to linear scale for rate calculation
sinr_random_linear = 10 ** (sinr_random / 10)
sinr_greedy_linear = 10 ** (sinr_greedy / 10)

# Calculate achievable rates
rate_random = np.log2(1 + sinr_random_linear)
rate_greedy = np.log2(1 + sinr_greedy_linear)

# Sort rates for CDF
cdf_rate_random = np.sort(rate_random)
cdf_rate_greedy = np.sort(rate_greedy)

# Plot CDF for the two allocation strategies
plt.figure()
plt.plot(cdf_rate_greedy, np.linspace(0, 1, len(cdf_rate_greedy)), label="Greedy Allocation")
plt.plot(cdf_rate_random, np.linspace(0, 1, len(cdf_rate_random)), label="Random Allocation")
plt.xlabel("Achievable Rate (bits/s/Hz)")
plt.ylabel("CDF")
plt.title("CDF of Achievable Rate for Different Allocation Strategies")
plt.legend()
plt.show()
