"""
Creates an HDF5 file from an IMS file including the mean and standard deviation of each channel.
Necessary preprocessing for the IMS file to be used in the prediction pipeline. Note that
this can take a long time to get the stats for each channel.
"""

import sys
import os
import h5py
import numpy as np


img_nm = sys.argv[1]
img_dir = sys.argv[2]
img_fn = img_dir+'/'+img_nm+'.ims'

channels = ['dapi', 'laminin', 'colopn']
ch_nums = [0,1,2]


output_fn = img_dir+'/'+img_nm+'.hdf5'
f_in = h5py.File(img_fn, 'r')
f_out = h5py.File(output_fn, 'w')


for i,j in enumerate(ch_nums):
    img_grp = f_out.create_group("/channels/" + channels[i])

    # Create datasets for full image ------------------
    # import data to memory
    x = f_in['DataSet/ResolutionLevel 0/TimePoint 0/Channel ' + str(j) + '/Data'][:]

    print(channels[i] + ' loaded')
    # Get Summary stats
    x_mean = np.mean(x)
    x_sd = np.std(x)
    x_mean_nonzero = np.mean(x[x != 0])
    x_sd_nonzero = np.std(x[x != 0])

    print('stats calculated')

    f_out['channels'][channels[i]].create_dataset("mean", data = x_mean)
    f_out['channels'][channels[i]].create_dataset("mean_nonzero", data = x_mean_nonzero)
    f_out['channels'][channels[i]].create_dataset("sd", data = x_sd)
    f_out['channels'][channels[i]].create_dataset("sd_nonzero", data = x_sd_nonzero)

    # add dataset as compressed gzip
    f_out['channels'][channels[i]].create_dataset("data", data = x, compression='gzip', compression_opts=9)

    print(channels[i] + ' saved')
    
    f_out.flush()
    del x
    


f_in.close()
f_out.close()
