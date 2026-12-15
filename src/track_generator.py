"""
Functions for generating tracks
"""

import os

import numpy as np

K_B = 1.380649e-23  # Boltzmann constant (J/K)

## diffusion coefficient
def compute_diffusion_coefficient(radius: float, temperature: float, dynamic_viscosity: float) -> float:
    """
    Calculate the diffusion coefficient using the Einstein relation.

    Parameters:
    - K_B: Boltzmann constant (J/K)
    - temperature: Temperature (K)
    - dynamic_viscosity: Dynamic viscosity (Pa·s)
    - radius: Particle radius (m)

    Returns:
    - Diffusion coefficient (m^2/s)
    """
    return (K_B * temperature) / (6 * np.pi * dynamic_viscosity * radius)


## generate track
def brownian_motion_track(
        num_steps: int,
        diffusion_coefficient: float,
        time_step: float = 0.02,
        seed: int | None = None,
        ) -> np.ndarray:
    """
    Generate a Brownian motion track.

    Parameters:
    - num_steps: Number of steps in the track
    - diffusion_coefficient: Diffusion coefficient (m^2/s)
    - time_step: Time step (s)
    - seed: Random seed for reproducibility

    Returns:
    - A 3D numpy array of shape (num_steps, 3) representing the x, y, and z positions at each step
    """
    rng = np.random.default_rng(seed)

    # Calculate the standard deviation of the displacement
    std_dev = np.sqrt(2 * diffusion_coefficient * time_step)

    # Generate random displacements for x, y, and z directions
    displacements = rng.normal(loc=0.0, scale=std_dev, size=(num_steps, 3))

    # Cumulative sum to get the track positions
    positions = np.vstack((np.zeros((1, 3)), np.cumsum(displacements, axis=0)))  # Start at the origin (0, 0, 0)
    positions_um = positions * 1e6
    positions_um = np.round(positions_um, decimals=4)  # Convert positions to micrometers

    times = np.round(np.arange(num_steps + 1) * time_step, decimals=2)  # Time array

    track = np.column_stack((times, positions_um))  # Combine time and positions into a single array
    return track


def random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    """
    Generate a random unit vector in 3D space.
    """
    vec = rng.normal(size=3)
    return vec / np.linalg.norm(vec)


def rotate_3d(u: np.ndarray, theta: float, phi: float) -> np.ndarray:
    """
    Rotate a 3D vector u by angles theta and phi.
    """
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])

    v_perp1 = np.cross(u, ref)
    v_perp1 /= np.linalg.norm(v_perp1)
    v_perp2 = np.cross(u, v_perp1)

    u_new = (u * np.cos(theta) + np.sin(theta) * (v_perp1 * np.cos(phi) + v_perp2 * np.sin(phi)))
    return u_new / np.linalg.norm(u_new)


def generate_motile_track(
        num_steps: int,
        time_step: float,
        diffusion_coefficient: float,
        swim_speed: float,
        tumble_rate: float,
        mean_tumble_angle_deg: float = 68.0,
        std_tumble_angle_deg: float = 36.0,
        seed: int | None = None,
        ) -> np.ndarray:
    """
    Generate a motile track.

    Parameters:
    - num_steps: Number of steps in the track
    - diffusion_coefficient: Diffusion coefficient (m^2/s)
    - swim_speed: Swimming speed (m/s)
    - tumble_rate: Rate of tumbling (rad/s)
    - mean_tumble_angle_deg: Mean angle of tumbling (degrees)
    - std_tumble_angle_deg: Standard deviation of tumbling angle (degrees)
    - time_step: Time step (s)
    - seed: Random seed for reproducibility

    Returns:
    - A 3D numpy array of shape (num_steps, 3) representing the x, y, and z positions at each step

    Notes:
    - No rotational diffusion
    """
    rng = np.random.default_rng(seed)

    ## pre-sample all thermal noise
    thermal_std = np.sqrt(2 * diffusion_coefficient * time_step)
    thermal_steps = rng.normal(0.0, thermal_std, size=(num_steps, 3))

    ## pre-sample all tumbling events
    p_tumble = 1.0 - np.exp(-tumble_rate * time_step)
    tumble_events = rng.random(num_steps) < p_tumble
    #tumble_indices = np.where(tumble_events)[0]

    ## active steps and orientation
    active_steps = np.zeros((num_steps, 3))
    heading = random_unit_vector(rng)

    mean_theta = np.deg2rad(mean_tumble_angle_deg)
    std_theta = np.deg2rad(std_tumble_angle_deg)

    for step in range(num_steps):
        if tumble_events[step]:
            theta = np.clip(rng.normal(mean_theta, std_theta), 0.0, np.pi)
            phi = rng.uniform(0.0, 2 * np.pi)
            heading = rotate_3d(heading, theta, phi)

        active_steps[step] = heading * swim_speed * time_step

    total_steps = thermal_steps + active_steps
    positions = np.vstack((np.zeros((1, 3)), np.cumsum(total_steps, axis=0)))  # Start at the origin (0, 0, 0)
    positions_um = positions * 1e6
    positions_um = np.round(positions_um, decimals=4)  # Convert positions to micrometers

    times = np.round(np.arange(num_steps + 1) * time_step, decimals=2)  # Time array

    track = np.column_stack((times, positions_um))  # Combine time and positions into a single array
    return track

def save_track_to_csv(track: np.ndarray, filename: str) -> None:
    np.savetxt(filename, track, delimiter="\t", header='', comments='', fmt='%.4f')


def main():
    # Example usage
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