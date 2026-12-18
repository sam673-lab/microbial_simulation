"""
reading and writing track files

"""

import pathlib
import random

import pandas as pd

from src.core import Track


def load_track(filepath: pathlib.Path, species_id: int) -> Track:
    """ load track from file and create Track object with array and species id """
    track_df = pd.read_csv(filepath, sep= "\t", header=None)
    track_array = track_df.to_numpy()
    smooth_track_array = track_array[:, [0, 1, 2, 3]] ## this gives the 'smoothed' track data in t, x, y, z
    
    return Track(track_id = species_id, data_array = smooth_track_array)


def pick_non_overlapping_tracks(tracks_list: list[str], n_items: int):
    """ create sets of n_sample non-overlapping tracks """
    shuffle_list = tracks_list[:]
    random.shuffle(shuffle_list)
    
    n_sample = len(shuffle_list) // n_items
    sets_of_items = []
    
    for i in range(n_sample):
        start = i*n_items
        end = start + n_items
        
        if end <= len(shuffle_list):
            sets_of_items.append(shuffle_list[start:end])
            
    return sets_of_items


##