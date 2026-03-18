# Channel Allocation for 6G In-X Subnetworks

This project implements and evaluates channel allocation strategies 
for ultra-dense 6G in-X subnetworks, where multiple devices compete 
for limited wireless resources within confined environments such as 
factories or offices.

## What it does
- Generates subnetwork topologies with varying device densities (2–16 devices)
- Implements SISA (Sub-band Interference-aware Scheduling Algorithm) 
  for dynamic channel allocation
- Simulates achievable rates across different subband configurations
- Analyses statistical performance using quantile metrics (0.5, 0.9, 0.95)
  over 1000 simulation snapshots
- Produces throughput distribution plots for min, max, and average rates

## Key results
- Evaluated performance across 2, 4, 8, 10, and 16 device scenarios
- Analysed achievable rate distributions under realistic interference conditions
- Compared subband allocation strategies using statistical quantile analysis

## Files
- `SISA.py` — Core scheduling algorithm implementation
- `channel_allocation.ipynb` — Main simulation and analysis notebook
- `subnetwork_generate.py` — Subnetwork topology generation
- `main_data_generation.py` — Channel data generation pipeline
- `helper_channel_allocation.py` — Helper functions
- `*.png` — Simulation result plots

## Tools & Libraries
- Python 3
- Jupyter Notebook
- NumPy
- Matplotlib

## Context
Part of M.Sc thesis work on resource allocation for 6G wireless systems 
at the University of Bremen.

## Author
Shelciya Uderagudi — M.Sc Communication & Information Technology,
University of Bremen
