"""
reading and writing track files

"""

import pathlib

import pandas as pd

from src.core import Track


def load_track(filepath: pathlib.Path, species_id: int) -> Track:
    """ load track from file and create Track object with array and species id """
    track_df = pd.read_csv(filepath, sep= "\t", header=None)
    track_array = track_df.to_numpy()
    smooth_track_array = track_array[:, [0, 1, 2, 3]] ## this gives the 'smoothed' track data in t, x, y, z
    
    return Track(track_id = species_id, data_array = smooth_track_array)


##