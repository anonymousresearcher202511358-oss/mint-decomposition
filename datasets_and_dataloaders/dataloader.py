import pandas as pd
from pandas import read_csv, DataFrame
import numpy as np
from scipy.io import loadmat
import datetime
from datetime import datetime
import os

def load_taipeiMRT(data_path="./mrt_data"):
    """
    Loads the Taipei MRT data from: https://sites.google.com/view/gbatch
    """
    # The following is specific to how the file system hierarchy
    stationnames_path = os.path.join(data_path, "station_name_en.txt")
    stationnames = np.squeeze(pd.read_csv(stationnames_path, dtype=str, encoding='utf-8-sig', header=None).to_numpy())
    stations_enter = [station+" enter" for station in stationnames] 
    stations_exit = [station+" exit" for station in stationnames] 
    columns_all = np.concatenate((np.array(['yyyymm','day','hour']),np.array(stations_enter),np.array(stations_exit)))
    all_data_path = os.path.join(data_path, "all_data.mat")
    d = loadmat(all_data_path)
    d = d['data']
    # Parse time columns
    yyyymm = d[:, 0].astype(int)
    day = d[:, 1].astype(int)
    hour = d[:, 2].astype(int)

    # Convert to datetime
    timestamps = pd.to_datetime({
        'year': yyyymm // 100,
        'month': yyyymm % 100,
        'day': day,
        'hour': hour
    })
    # Save as Series
    timestamps = pd.Series(timestamps, name='timestamps')
    pd.set_option('display.max_rows', 100)
    print(timestamps.head(100))
    d = d.transpose()
    allstationdata = pd.DataFrame(d,columns_all) # load all station data into dataframes
    allstationdata = allstationdata.T
    allstationdata['timestamps'] = timestamps


    return allstationdata

def load_opsd_data(data_path= ".opsd-time_series-2020-10-06"):
    dataset = None
    print("Looking for files in:", data_path)
    for (root,dirs,files) in os.walk(data_path):
        print(files)
        for f in files:
            if "60min_singleindex.csv" in f:
                dataset = read_csv(os.path.join(data_path, f))
                break
    print("Loaded OPSD dataset with shape:", dataset.shape)

    fullcountrylist = []
    for k in dataset.keys():
        if "load_actual_entsoe_transparency" in k:
            if "50hertz" not in k:
                fullcountrylist.append(k)


    l = ['Austria', 'Cyprus', 'Germany', 'Denmark', 'Estonia', 'Spain', 'Great Britain', 'United Kingdom', 'Greece', "Croatia",  'Hungary', 'Italy','Lithuania','Latvia', 'Norway', 'Portugal', 'Sweden', 'Slovakia']

    col_names = ['AT_load_actual_entsoe_transparency','CY_load_actual_entsoe_transparency',  'DE_load_actual_entsoe_transparency', 'DK_load_actual_entsoe_transparency', 'EE_load_actual_entsoe_transparency', 'ES_load_actual_entsoe_transparency', 'GB_GBN_load_actual_entsoe_transparency', 'GB_UKM_load_actual_entsoe_transparency', 'GR_load_actual_entsoe_transparency','HR_load_actual_entsoe_transparency', 'HU_load_actual_entsoe_transparency', 'IT_load_actual_entsoe_transparency', 'LT_load_actual_entsoe_transparency', 'LV_load_actual_entsoe_transparency',  'NO_load_actual_entsoe_transparency', 'PT_load_actual_entsoe_transparency', 'SE_load_actual_entsoe_transparency', 'SK_load_actual_entsoe_transparency']

    eighteen_countries = DataFrame()
    eighteen_countries['utc_timestamp'] = dataset['utc_timestamp']
    
    
    for lk_idx in range(len(col_names)):
        lk = col_names[lk_idx]
        ts = dataset[lk]
        ts = np.ma.masked_where(ts>200000,ts)
        eighteen_countries[l[lk_idx]] = ts
    
    return eighteen_countries


def load_large_st_data(year=2019, data_path='./LargeST-main/data/ca/largest/'):
    """
    Loads the LargeST dataset (California traffic flow data) and forces 32-bit types.
    """
    year = str(year)

    print(data_path)
    
    ca_his = pd.read_hdf(os.path.join(data_path, f'ca_his_raw_{year}.h5'))
    
    ca_his = ca_his.astype(np.float32)

    ca_his = (
    ca_his
    .groupby(pd.Grouper(freq="15T"))
    .mean()
    .astype(np.float32)
    )
    
    ca_his = ca_his.fillna(0)
    
    ca_his = ca_his.astype(np.float32)

    ca_his.to_hdf(os.path.join(data_path, 'ca_his_' + year + '.h5'), key='t', mode='w')

    df = pd.read_hdf(os.path.join(data_path, 'ca_his_' + year + '.h5'))
    
    return df


def load_electricity_data(data_path = "./electricityloaddiagrams20112014/LD2011_2014.txt"):
    df = pd.read_csv(data_path, sep = ";")
    df.rename(columns = {"Unnamed: 0": "Index"}, inplace = True)
    df.set_index("Index", inplace=True)
    
    df = df.assign(
    **{
        col: pd.to_numeric(
            df[col].astype(str).str.replace(",", ".", regex=False),
            errors="coerce"
        ).div(4)
        for col in df.columns if col != "timestamps"
    }
    )   
    
    return df

    
    
