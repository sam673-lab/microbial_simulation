import numpy as np

from src.core import Track
from src.track_utils import load_track


def test_load_track_correctly_parses_file(tmp_path):
    sample_file = tmp_path / 'sample_track.txt'
    sample_content = (
        "0.0\t10.5\t20.2\t30.1\t999.0\n"
        "1.0\t11.0\t21.5\t31.0\t888.0\n"
    )

    sample_file.write_text(sample_content)
    
    expected_array = np.array([
        [0.0, 10.5, 20.2, 30.1],
        [1.0, 11.0, 21.5, 31.0],
    ])

    species_id = 2

    result = load_track(filepath=sample_file, species_id=species_id)

    ## assertions
    assert isinstance(result, Track)
    assert result.track_id == species_id
    assert result.data.shape == (2, 4)
    np.testing.assert_allclose(result.data, expected_array)


##