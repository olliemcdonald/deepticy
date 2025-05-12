"""
Get prediction statistics comparing individual output boxes from the predicted
image and the true image. Can determine the size of boxes you want to compare
on in order to compare networks that spit out different sizes
"""
import h5py
import sys, os
import json
import numpy as np
os.chdir('./deepticy')

# Input arguments:
# arg 1: image 1
# arg 2: channel 1
# arg 3: image 2
# arg 4: channel 2
# arg 5: results_filename (without extension)
# arg 6,7,8: z,y,x dimensions for comparison



img1_fn = sys.argv[1]
ch1 = sys.argv[2]
img2_fn = sys.argv[3]
ch2 = sys.argv[4]

img1 = h5py.File(img1_fn, 'r')
img2 = h5py.File(img2_fn, 'r')

results_filename = sys.argv[5]

sh1 = img1[ch1].shape
sh2 = img2[ch2].shape
assert(sh1 == sh2)

if sys.argv[6]:
    z_dim = int(sys.argv[6])
else:
    z_dim = 64

if sys.argv[7]:
    y_dim = int(sys.argv[7])
else:
    y_dim = 256
    
if sys.argv[8]:
    x_dim = int(sys.argv[8])
else:
    x_dim = 256
    
target_dim = z_dim,y_dim,x_dim
    
    
def calc_ssim(x,y,k1=0.01,k2=0.03):
    L = 255
    mu_x = x.mean()
    mu_y = y.mean()
    Sig = np.cov(x,y)
    s2_x = Sig[0,0]
    s2_y = Sig[1,1]
    s_xy = Sig[0,1]
    c1 = (k1 * L)**2
    c2 = (k2 * L)**2
    ssim=(2 * mu_x * mu_y + c1) * (2 * s_xy + c2) / ((mu_x**2 + mu_y**2 + c1) * (s2_x + s2_y + c2))
    return ssim

def tanimoto_loss(x,y,power=2.0,smooth=0.0):
    num=np.sum(x*y)
    denom=np.sum(np.power(x,power)+np.power(y,power)) - num
    num_comp=np.sum((1 - x) * (1 - y))
    denom_comp=np.sum(np.power((1 - x), power) + np.power((1 - y), power)) - num_comp
    coeff=(((num + smooth) / (denom + smooth)) + ((num_comp + smooth) / (denom_comp + smooth))) / 2.0
    return 1 - np.mean(coeff)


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

mse = np.zeros(n_it)
corr = np.zeros(n_it)
ssim = np.zeros(n_it)
tanimoto = np.zeros(n_it)

mean_2 = np.zeros(n_it)
nonzero_2 = np.zeros(n_it)
mean_2_nonzero = np.zeros(n_it)
mean_1 = np.zeros(n_it)
nonzero_1 = np.zeros(n_it)
mean_1_nonzero = np.zeros(n_it)

x = np.zeros(n_it)
y = np.zeros(n_it)
z = np.zeros(n_it)
slice_id = np.zeros(n_it)

for di in range(n_deep):
    for hi in range(n_high):
        for wi in range(n_wide):
            
            start_pix = (di * slide_d, hi * slide_h, wi * slide_w)
            z[it] = start_pix[0]
            y[it] = start_pix[1]
            x[it] = start_pix[2]
            slice_id[it] = it
            
            img_1 = img1[ch1][start_pix[0]:(start_pix[0] + target_dim[0]),
                                 start_pix[1]:(start_pix[1] + target_dim[1]),
                                 start_pix[2]:(start_pix[2] + target_dim[2])].astype('uint8').flatten()
            
            img_2 = img2[ch2][start_pix[0]:(start_pix[0] + target_dim[0]),
                                 start_pix[1]:(start_pix[1] + target_dim[1]),
                                 start_pix[2]:(start_pix[2] + target_dim[2])].astype('uint8').flatten()
            

            
            # Mean squared error between true and 1icted
            mse[it] = np.square(img_2 - img_1).mean()
            # Correlation
            corr[it] = np.corrcoef(img_2, img_1)[0,1]
            # SSIM
            ssim[it] = calc_ssim(img_2, img_1)
            tanimoto[it] = tanimoto_loss(img_2, img_1)

            mean_2[it] = img_2.mean()
            nonzero_2[it] = np.count_nonzero(img_2) / np.prod(img_2.shape)
            mean_2_nonzero[it] = img_2[np.nonzero(img_2)].mean()

            mean_1[it] = img_1.mean()
            nonzero_1[it] = np.count_nonzero(img_1) / np.prod(img_1.shape)
            mean_1_nonzero[it] = img_1[np.nonzero(img_1)].mean()

            if np.mod(it, 1000) == 0:
                print(it)
            
            it += 1

            
if results_filename.split('.')[-1] == "npz":
    outfile = results_filename
else:
    outfile = results_filename + '.npz'
    
#np.savez(outfile, mean_dapi, nonzero_dapi, mean_dapi_nonzero, mse, corr, tp, tn, fp, fn)
np.savez(outfile,
         mean_1=mean_1, nonzero_1=nonzero_1, mean_1_nonzero=mean_1_nonzero,
         mean_2=mean_2, nonzero_2=nonzero_2, mean_2_nonzero=mean_2_nonzero,
         mse=mse, corr=corr, ssim=ssim, tanimoto=tanimoto, x=x, y=y, z=z, slice_id=slice_id)
