"""
analysis functions for getting stats from tracks

"""
import numpy as np


def get_rmsd(track_array: np.ndarray):
    """ get the root mean square displacement """
    delta_xyz = np.diff(track_array[:, [1, 2, 3]], axis=0)
    squared_diff = np.sum(np.square(delta_xyz), axis=1)
    mean_squared_diff = np.mean(squared_diff)
    
    return np.sqrt(mean_squared_diff)


def get_velocity_values(track_array: np.ndarray, timestep=0.02):
    """ get the velocity values in um/s """
    delta_xyz = np.diff(track_array[:, [1, 2, 3]], axis=0)
    
    return np.linalg.norm(delta_xyz, axis=1) / timestep


def get_angle_values(track_array: np.ndarray, timestep=0.02):
    """ get angular velocity of tracks in deg/s """
    delta_xyz = np.diff(track_array[:, [1, 2, 3]], axis=0)
    norms = np.linalg.norm(delta_xyz, axis=1).reshape(-1,1)
    unit_vectors = delta_xyz / norms
    
    dot_products = np.sum(unit_vectors[:-1] * unit_vectors[1:], axis=1)
    angles = np.arccos(np.clip(dot_products, -1.0, 1.0))
    
    return (180 * (angles / np.pi)) / timestep


def get_bulk_stats(values_list: np.ndarray):
    """ get the mean, std, median from list of velocities or angles """
    
    mean_value = np.mean(values_list)
    std_value = np.std(values_list)
    median_value = np.median(values_list)
    
    return [mean_value,
            std_value,
            median_value]


##