import numpy as np

def SISA_updated(ch_coef, config, snapshots, num_subnetworks, num_subbands, num_rounds=3, convergence_threshold=0.01):
    # Initialize random allocation
    allocation = np.random.randint(0, num_subbands, size=(num_subnetworks, snapshots), dtype=int)
    
    # Initialize the weights matrix to store SINR values for each subnetwork
    weights = np.zeros((num_subnetworks, num_subbands))

    # Initialize a penalty matrix to track overused subbands
    penalty = np.zeros(num_subbands)

    # Initialize a list to store sum weighted interference for each iteration
    sum_weighted_interference_list = []

    for snapshot in range(snapshots):  # Iterate over each snapshot
        print(f"SISA Snapshot {snapshot + 1}/{snapshots}")

        # Initialize interference matrix for each subband
        interference_subband = np.zeros(num_subbands)

        for round in range(num_rounds):  # Each round for the current snapshot
            print(f"  Round {round + 1}/{num_rounds}")

            # Previous allocation for convergence checking
            previous_allocation = allocation[:, snapshot].copy()

            # Reset interference before starting this round
            interference_subband.fill(0)

            # Each subnetwork updates its allocation in each round
            for subnetwork in range(num_subnetworks):
                print(f"    Updating allocation for Subnetwork {subnetwork + 1}/{num_subnetworks}")

                # Calculate SINR for the current subnetwork's allocation across all subbands
                current_sinr = np.zeros(num_subbands)

                for subband in range(num_subbands):
                    desired_signal_power = config.max_power * np.abs(ch_coef[snapshot, subband, subnetwork, subnetwork]) ** 2
                    
                    # Calculate interference from other subnetworks using the same subband
                    interference = np.sum([
                        config.max_power * np.abs(ch_coef[snapshot, subband, other_subnetwork, subnetwork]) ** 2
                        for other_subnetwork in range(num_subnetworks) if other_subnetwork != subnetwork
                    ])

                    noise = config.noise_power

                    # Apply a penalty to overused subbands
                    penalty_factor = 1 + 0.1 * penalty[subband]  # Increase penalty factor if subband is overused

                    # Calculate the sum of weighted interference across all subnetworks and subbands for this snapshot
                    sum_weighted_interference = np.sum(interference_subband) 

                    # Append the sum weighted interference to the list
                    sum_weighted_interference_list.append(sum_weighted_interference)

                    # Calculate SINR for the current subband (with penalty)
                    current_sinr[subband] = desired_signal_power / (interference + noise) / penalty_factor
                   
                # Store SINR values for the current subnetwork in the weights matrix
                weights[subnetwork, :] = current_sinr

                # Select the subband with the maximum SINR for this subnetwork
                best_subband = np.argmax(weights[subnetwork, :])

                # Update the allocation for this subnetwork
                allocation[subnetwork, snapshot] = best_subband

                # Update the total interference in that subband due to this subnetwork
                interference_subband[best_subband] += config.max_power * np.abs(ch_coef[snapshot, best_subband, subnetwork, subnetwork]) ** 2

            # After all subnetworks have updated their allocations, print the updated SINR
            print(f"  All subnetworks updated their allocations in Round {round + 1}/{num_rounds}")

            # Update SINR for each subnetwork after this iteration, using the new interference
            for subnetwork in range(num_subnetworks):
                for subband in range(num_subbands):
                    desired_signal_power = config.max_power * np.abs(ch_coef[snapshot, subband, subnetwork, subnetwork]) ** 2

                    # Use the updated interference from all subnetworks that allocated this subband
                    interference = interference_subband[subband]

                    noise = config.noise_power
                    weights[subnetwork, subband] = desired_signal_power / (interference + noise)

            # Penalize subbands that are overused in this round
            for subnetwork in range(num_subnetworks):
                used_subband = allocation[subnetwork, snapshot]
                penalty[used_subband] += 1  # Add penalty for subbands used too often

            # Check for convergence by comparing the allocation changes
            if np.max(np.abs(allocation[:, snapshot] - previous_allocation)) < convergence_threshold:
                print(f"  Converged after Round {round + 1}/{num_rounds}")
                break  # Break if converged

    return allocation, weights, sum_weighted_interference_list


# Call SISA_updated and get the sum weighted interference list
#sisa_allocation, weights_matrix, sum_weighted_interference_list = SISA_updated(
#    ch_coef, config, snapshots, num_subnetworks, num_subbands, num_rounds=3
#)
