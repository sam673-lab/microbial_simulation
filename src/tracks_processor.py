"""
Methods to process tracks and create training data for ML and DL methods
"""

import os
import pathlib
import random

import scipy
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

from src.core import Track
from src.track_utils import load_track
from src.tracks_analysis import (
    get_angle_values,
    get_bulk_accel_stats,
    get_bulk_stats,
    get_velocity_values,
    pick_non_overlapping_tracks,
)


def interpolate_track(track: Track, exp_time_gap = 0.02) -> Track:
    """ fill in the missing bits of track """
    track_id = track.track_id
    
    time_series = track.data[:, 0]
    coord_series = track.data[:, [1, 2, 3]]
    
    ## find full timestamps 
    num_steps = int(np.round((time_series[-1] - time_series[0]) / exp_time_gap)) + 1
    time_array = np.linspace(time_series[0], time_series[-1], num_steps)

    ## fit cubic spline and fill missing values
    coord_cs = scipy.interpolate.CubicSpline(time_series, coord_series, axis=0)
    coord_array = np.round(coord_cs(time_array), 5)
    
    combined_array = np.column_stack((time_array, coord_array))
    
    return Track(track_id=track_id, data_array=combined_array)


def moving_average(values_array: np.ndarray, n: int = 5) -> np.ndarray:
    """ take rolling average over n values """
    return np.convolve(values_array, np.ones(n), mode='valid') / n


def get_features(track_files: list[pathlib.Path], framerate: int):
    """ combine features of all tracks for prediction """
    #track_files = [f for f in tracks_path.glob('*txt') if f.is_file()]
    print(f"Processing {len(track_files)} tracks.")
    
    vels, angles = [], []
    
    for track_file in track_files:
        ## read in track and interpolate
        track_object = load_track(track_file, 0) # species ident is irrelevant
        interpolated_track = interpolate_track(track_object, exp_time_gap=1/framerate)
        
        ## get physical features
        vel_values = get_velocity_values(interpolated_track.data)
        angle_values = get_angle_values(interpolated_track.data)
        
        vels.extend(moving_average(vel_values)) ## smooth with moving average (makes more sense with noisy expermental data)
        angles.extend(moving_average(angle_values))

    feature_stats = [
        *get_bulk_stats(vels),
        *get_bulk_stats(angles),
    ]
    
    physical_col_names = [
        'velocity_mean_value',
        'velocity_std_value',
        'velocity_median_value',
        'angle_mean_value',
        'angle_std_value',
        'angle_median_value'
        ]

    features_df = pd.DataFrame([feature_stats], columns=physical_col_names)
    return features_df


class TrackProcessorML:
    def __init__(self, config_path) -> None:
        self.config_path = config_path
        
        self.tracks_paths: list[str] = [] # list of paths to tracks
        self.track_ids: list[int] = [] # associated track ids (if creating train/test data)
        self.features_df: pd.DataFrame | None = None # to store the features
        self.save_path: str | None = None # path to save feature csv to

        self.tracks_subsets: list[int] = [] # subsets of tracks to get combined features for
        self.total_tracks: int | None = None # total number of tracks to use - i.e. if this is less than the number of tracks in the folder, then this many wil be selected
        
        self.framerate: int | None = None # framerate of the tracks
        self.timestep: float | None = None
        
    def parse_config(self):
        """ read in config.yaml to get list of input videos, species(classes) and the output path """
        
        with open(self.config_path) as f:
            config_data = yaml.safe_load(f)
            
        self.tracks_paths = config_data['tracks_paths']
        self.track_ids = config_data['track_ids']
        self.save_path = pathlib.Path(config_data['save_path'])

        self.total_tracks = config_data['total_tracks']
        
        if config_data['num_tracks'] == None:
            self.num_tracks = [1, 3, 5, 10, 25, 50, 100]
        else:
            self.num_tracks = config_data['num_tracks']

        self.framerate = config_data['framerate']
        self.timestep = float(1 / self.framerate)
        
        
    def read_in_and_process_data_physical_stats(self,
                                                tracks_paths: list[pathlib.Path],
                                                track_ids: list[int],
                                                train: bool = True
                                                ) -> pd.DataFrame:
        """ Read tracks and compute physical features for subsets of tracks, and return feature dataframe """

        subfolder = 'train' if train else 'test'
        tracks_paths = [pathlib.Path(path) / subfolder for path in tracks_paths]
        total_track_subset_size = self.num_train_tracks if train else self.num_test_tracks
        
        training_features_list = []
        
        for tracks_path, track_id in zip(tracks_paths, track_ids):
            all_tracks = os.listdir(tracks_path)
            
            ## list track names to go through
            if total_track_subset_size is not None and total_track_subset_size < len(os.listdir(tracks_path)):
                track_names = random.sample(all_tracks, total_track_subset_size)
            else:
                track_names = all_tracks

            print("\n")
            print(f"Processing {len(track_names)} tracks, from {tracks_path}")

            ## go through different number of tracks here
            for number_of_tracks in self.num_tracks:

                if number_of_tracks == 1:
                    track_subsets = [[name] for name in track_names]
                else:
                    track_subsets = pick_non_overlapping_tracks(track_names, number_of_tracks)

                print(f"Creating track stats for {number_of_tracks} track subsets...")

                for subset in track_subsets:
                    subset_vel_values, subset_angle_values, subset_accel_values, subset_angular_accel_values = [], [], [], []

                    for track_name in subset:
                        current_track = load_track(tracks_path / track_name, track_id)
                        interpolated_track = interpolate_track(current_track)

                        ## get values
                        vel_values = get_velocity_values(interpolated_track.data)
                        angle_values = get_angle_values(interpolated_track.data)
                        # accel values
                        accel_values = np.diff(vel_values) / self.timestep
                        angular_accel = np.diff(angle_values) / self.timestep

                        ## smooth
                        smooth_vel_values = moving_average(vel_values)
                        smooth_angle_values = moving_average(angle_values)
                        smooth_accel = moving_average(accel_values)
                        smooth_angular_accel = moving_average(angular_accel)

                        ## add all the tracks together
                        subset_vel_values.extend(smooth_vel_values)
                        subset_angle_values.extend(smooth_angle_values)
                        subset_accel_values.extend(smooth_accel)
                        subset_angular_accel_values.extend(smooth_angular_accel)

                    ## get bulk stats from the combined values
                    bulk_vel_values = get_bulk_stats(subset_vel_values)
                    bulk_angle_values = get_bulk_stats(subset_angle_values)
                    bulk_accel_values = get_bulk_accel_stats(subset_accel_values)
                    bulk_angular_accel_values = get_bulk_accel_stats(subset_angular_accel_values)

                    ## add stats to list
                    feature_stats = ['combined_track', int(track_id), int(number_of_tracks)]
                    feature_stats.extend(bulk_vel_values)
                    feature_stats.extend(bulk_angle_values)
                    feature_stats.extend(bulk_accel_values)
                    feature_stats.extend(bulk_angular_accel_values)

                    training_features_list.append(feature_stats)
                        
        
        ## convert training features to DataFrame
        training_features_col_names = ['track_name',
                                       'track_id',
                                       'number_of_tracks',
                                       'velocity_mean_value',
                                       'velocity_std_value',
                                       'velocity_skew_value',
                                       'velocity_kurtosis_value',
                                       'velocity_median_value',
                                       'velocity_iqr_value',
                                       'velocity_percentile_ratio',
                                       'velocity_mode_value',
                                       'velocity_bimodality_coeff',
                                       'velocity_no_of_peaks',
                                       'velocity_peak_range',
                                       'velocity_entropy',
                                       'angle_mean_value',
                                       'angle_std_value',
                                       'angle_skew_value',
                                       'angle_kurtosis_value',
                                       'angle_median_value',
                                       'angle_iqr_value',
                                       'angle_percentile_ratio',
                                       'angle_mode_value',
                                       'angle_bimodality_coeff',
                                       'angle_no_of_peaks',
                                       'angle_peak_range',
                                       'angle_entropy',
                                       'acceleration_mean',
                                       'acceleration_std',
                                       'acceleration_max',
                                       'acceleration_min',
                                       'angular_acceleration_mean',
                                       'angular_acceleration_std',
                                       'angular_acceleration_max',
                                       'angular_acceleration_min']
        
        self.features_df = pd.DataFrame(training_features_list, columns=training_features_col_names)
        return self.features_df
        

    def save(self, output_path: pathlib.Path):
        print(f"Saving to {output_path}")
        self.features_df.to_csv(output_path, index=False)
        
        #preds_path = output_path.parent / f"lstm_preds_{output_path.name}"
        #self.preds_df.to_csv(preds_path, index=False)