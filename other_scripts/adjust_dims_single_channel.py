"""
Performed after prediction to adjust the dimensions of the predicted images to match
the original image for a single file.
The IMS has metadata for dimensions that Imaris reads in and it does not match with the true
tensor dimension of the data since the true data is in blocks and zero-padded
"""

import h5py
import numpy as np
import sys

new_img = sys.argv[1]
orig_img = sys.argv[2]

orig_img = h5py.File(orig_img, 'r')
new_img = h5py.File(new_img, 'r+')


new_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeX'] = orig_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeX']
new_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeY'] = orig_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeY']
new_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeZ'] = orig_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeZ']

new_img['/DataSetInfo/Image'].attrs['X'] = orig_img['/DataSetInfo/Image'].attrs['X']
new_img['/DataSetInfo/Image'].attrs['Y'] = orig_img['/DataSetInfo/Image'].attrs['Y']
new_img['/DataSetInfo/Image'].attrs['Z'] = orig_img['/DataSetInfo/Image'].attrs['Z']

new_img['/DataSetInfo/Image'].attrs['ExtMax0'] = orig_img['/DataSetInfo/Image'].attrs['ExtMax0']
new_img['/DataSetInfo/Image'].attrs['ExtMax1'] = orig_img['/DataSetInfo/Image'].attrs['ExtMax1']
new_img['/DataSetInfo/Image'].attrs['ExtMax2'] = orig_img['/DataSetInfo/Image'].attrs['ExtMax2']

new_img.close()
orig_img.close()
