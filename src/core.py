"""
core py script for working with holo track data and ML
"""

import numpy as np


class Track:
    """ simple track class to store the track array and the species identification """
    def __init__(self, track_id: int, data_array: np.ndarray):
        self.track_id = track_id
        ## data_array is a np array in the form [t, x, y, z]
        self.data = data_array
        
    @property
    def duration(self):
        return self.data[-1, 0] - self.data[0, 0]