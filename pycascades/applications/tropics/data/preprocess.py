import os
import glob
import netCDF4
import numpy as np


def example_network():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pattern = os.path.join(base_dir, "both_1deg_2003_*.nc")
    mean_files = np.sort(np.array(glob.glob(pattern)))
    mean_files = np.concatenate((mean_files[9:], mean_files[:9]))

    precipitation_values = np.array(
        [netCDF4.Dataset(x)["rain"][:] for x in mean_files]
    )
    links = np.array([netCDF4.Dataset(x)["network"][:, :] for x in mean_files])
    coordinates = netCDF4.Dataset(mean_files[0])
    return {
        "coordinates": {
            "lat": coordinates["lat"][:],
            "lon": coordinates["lon"][:],
        },
        "precipitation": np.sum(precipitation_values, axis=0),
        "flows": np.sum(links, axis=0),
    }
