import os
import sys

# ensure mplot_python package path and parent are in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from datasets_and_dataloaders.dataloader import load_taipeiMRT
from mplot_python.co_clustering_experiment import co_clustering_experiment
import numpy as np
import random
random.seed(42)
np.random.seed(42)

"""
To run this test, download the Taipei MRT dataset folder from 
https://sites.google.com/view/gbatch
and place the 'mrt_data' folder as a top-level subfolder in 
datasets_and_dataloaders. Then run this script.
"""

if __name__ == '__main__':
    print("panda_yoyo: initiating taipei")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'datasets_and_dataloaders', 'mrt_data')

    allstationdata = load_taipeiMRT(data_path=data_path)

    print(len(allstationdata))

     
    timestamps = allstationdata["timestamps"]
    subsequenceLength = 146

    listOfStationsRaw= []

    with open(os.path.join(data_path, 'station_name_en.txt'), 'r') as listFile:
        lines = listFile.readlines()
        for line in lines:
            line = line.strip()
            listOfStationsRaw.append(line + " enter")

    listOfStationsRaw[0] = "Songshan Airport enter"

    listOfStationsFinal = listOfStationsRaw[0:15] + listOfStationsRaw[17:]

    print(len(listOfStationsFinal))
    print(len(listOfStationsRaw))

    
    # Run the experiment function for 200 trials and print the resulting proportions
    h1, h2, h3, h4, hlast, hAll = co_clustering_experiment(
        allstationdata,
        listOfStationsFinal,
        subsequenceLength,
        258,
        12,
        0.15,
        sensor_side_mat="C",
        s=6,
        dataframe_name="All Stations Taipei",
        num_trials=50,
    )

    print("FINALS")
    print(f"Hypothesis 1 Frequency: {h1}")
    print(f"Hypothesis 2 Frequency: {h2}")
    print(f"Hypothesis 3 Frequency: {h3}")
    print(f"Hypothesis 4 Frequency: {h4}")
    print(f"Last Three Hypotheses Frequency: {hlast}")
    print(f"All Hypotheses Frequency: {hAll}")

