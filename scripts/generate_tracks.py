import os

import numpy as np

from src.track_generation import (
    compute_diffusion_coefficient,
    generate_motile_track,
    save_track_to_csv,
)


def main():
    # global parameters
    temperature = 300  # Temperature in Kelvin
    dynamic_viscosity = 0.001  # Dynamic viscosity in Pa·s
    num_steps = 1000
    time_step = 0.02  # Time step in seconds


    ########################################
    ## change these for different species ##
    ########################################
    radius = 2e-6  # Particle radius in meters
    swim_speed = 22e-6  # Swimming speed in m/s
    tumble_rate = 2.0 # Tumble rate in rad/s
    mean_tumble_angle_deg = 100.0
    std_tumble_angle_deg = 50.0

    """
    E. coli parameters (species 1)
    radius = 1e-6
    swim_speed = 25e-6
    tumble_rate = 1.0
    mean_tumble_angle_deg = 68.0
    std_tumble_angle_deg = 36.0

    species 2
    radius = 2e-6
    swim_speed = 40e-6
    tumble_rate = 1.5
    mean_tumble_angle_deg = 160.0
    std_tumble_angle_deg = 25.0

    species 3
    radius = 1e-6
    swim_speed = 30e-6
    tumble_rate = 1.6
    mean_tumble_angle_deg = 71.0
    std_tumble_angle_deg = 48.0
    
    species 4
    radius = 2e-6
    swim_speed = 22e-6
    tumble_rate = 2.0
    mean_tumble_angle_deg = 100.0
    std_tumble_angle_deg = 50.0   

    """


    diffusion_coefficient = compute_diffusion_coefficient(radius, temperature, dynamic_viscosity)

    ## Create N tracks and save them in a location
    N_tracks = 1000
    save_loc = "tracks/species_4/"
    if not os.path.exists(save_loc):
        os.makedirs(save_loc)
    master_rng = np.random.default_rng(42)  # Master random number generator for reproducibility

    for i in range(N_tracks):
        track = generate_motile_track(
            num_steps=num_steps,
            time_step=time_step,
            diffusion_coefficient=diffusion_coefficient,
            swim_speed=swim_speed,
            tumble_rate=tumble_rate,
            mean_tumble_angle_deg=mean_tumble_angle_deg,
            std_tumble_angle_deg=std_tumble_angle_deg,
            seed=master_rng
        )
        save_track_to_csv(track, f"{save_loc}/track_{i}.txt")


if __name__ == "__main__":
    main()