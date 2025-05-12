"""
Get statistics for  individual output boxes from the the true image.
Can determine the size of boxes you want to compare
on in order to compare networks that spit out different sizes
"""
import h5py
import sys, os
import json
import numpy as np
os.chdir('./deepticy')

# Input arguments:
# arg 1: image hdf5 file
# arg 2: results filename (without extension)
# arg 3,4,5: z,y,x dimensions for comparison



img1_fn = sys.argv[1]

img1 = h5py.File(img1_fn, 'r')

results_filename = sys.argv[2]

img_channels = list(img1['/channels/'].keys())
sh1 = img1['/channels/'+img_channels[0]+'/data/'].shape

if sys.argv[3]:
    z_dim = int(sys.argv[3])
else:
    z_dim = 64

if sys.argv[4]:
    y_dim = int(sys.argv[4])
else:
    y_dim = 256
    
if sys.argv[5]:
    x_dim = int(sys.argv[5])
else:
    x_dim = 256
    
target_dim = z_dim,y_dim,x_dim
    
    
# Set up number of tiles to pull from image
t_depth, t_height, t_width = sh1
slide_d, slide_h, slide_w = target_dim
n_deep, n_high, n_wide = ((t_depth - target_dim[0]) // slide_d + 1,
                          (t_height - target_dim[1]) // slide_h + 1,
                          (t_width - target_dim[2]) // slide_w + 1)

if np.mod(t_depth, slide_d) != 0:
    n_deep += 1
if np.mod(t_height, slide_h) != 0:
    n_high += 1
if np.mod(t_width, slide_w) != 0:
    n_wide += 1
    
    
# Import in each of the images and get the stats to compare image 1 and image 2
# and proportion of dapi, etc.
it = 0
n_it = n_deep * n_high * n_wide


tile_dict = {}
for ch in img_channels:
    tile_dict['mean_'+ch] = np.zeros(n_it)
    tile_dict['nonzero_'+ch] = np.zeros(n_it)
    tile_dict['mean_nonzero_'+ch] = np.zeros(n_it)


tile_dict['x'] = np.zeros(n_it)
tile_dict['y'] = np.zeros(n_it)
tile_dict['z'] = np.zeros(n_it)
tile_dict['slice_id'] = np.zeros(n_it)

for di in range(n_deep):
    for hi in range(n_high):
        for wi in range(n_wide):
            
            start_pix = (di * slide_d, hi * slide_h, wi * slide_w)
            tile_dict['z'][it] = start_pix[0]
            tile_dict['y'][it] = start_pix[1]
            tile_dict['x'][it] = start_pix[2]
            tile_dict['slice_id'][it] = it
            
            for ch in img_channels:
                ch_loc = '/channels/'+ch+'/data/'
                img_1 = img1[ch_loc][start_pix[0]:(start_pix[0] + target_dim[0]),
                                     start_pix[1]:(start_pix[1] + target_dim[1]),
                                     start_pix[2]:(start_pix[2] + target_dim[2])].astype('uint8').flatten()
            
                tile_dict['mean_'+ch][it] = img_1.mean()
                tile_dict['nonzero_'+ch][it] = np.count_nonzero(img_1) / np.prod(img_1.shape)
                tile_dict['mean_nonzero_'+ch][it] = img_1[np.nonzero(img_1)].mean()

            if np.mod(it, 1000) == 0:
                print(it)
            
            it += 1

            
if results_filename.split('.')[-1] == "npz":
    outfile = results_filename
else:
    outfile = results_filename + '.npz'
    
#np.savez(outfile, mean_dapi, nonzero_dapi, mean_dapi_nonzero, mse, corr, tp, tn, fp, fn)
kwargs = {key: tile_dict[key] for key in tile_dict.keys()}
np.savez(outfile, **kwargs)
