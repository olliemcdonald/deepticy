"""
Performs Z-projection and save as png
"""

import sys
import h5py
import os
import numpy as np
from PIL import Image

img_fn = sys.argv[1]

img_dir = "/".join(img_fn.split("/")[0:-1])+"/"
img_name = img_fn.split("/")[-1]

png_file = ".".join(img_fn.rsplit(".")[0:-1]) + ".png"

g = h5py.File(img_fn, 'r')

img = g['DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data'][:]
im = Image.fromarray(np.amax(img, 0))
im.save(png_file, "PNG")
g.close()
