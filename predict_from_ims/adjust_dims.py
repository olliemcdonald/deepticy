"""
Performed after prediction to adjust the dimensions of the predicted images to match
the original image for all channels.
The IMS has metadata for dimensions that Imaris reads in and it does not match with the true
tensor dimension of the data since the true data is in blocks and zero-padded
"""

import h5py
import numpy as np
import sys

input_img = sys.argv[1]
prediction_folder = sys.argv[2]
training_image = prediction_folder + '.ims'

f = h5py.File(input_img, 'r')

mk_img = h5py.File(prediction_folder + "/mk_pred.ims", 'r+')
cd105_img = h5py.File(prediction_folder + "/cd105_pred.ims", 'r+')
bodipy_img = h5py.File(prediction_folder + "/bodipy_pred.ims", 'r+')
sca1_img = h5py.File(prediction_folder + "/sca1_pred.ims", 'r+')
enmc_img = h5py.File(prediction_folder + "/enmc_pred.ims", 'r+')

mk_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeX'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeX']
mk_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeY'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeY']
mk_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeZ'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeZ']

cd105_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeX'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeX']
cd105_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeY'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeY']
cd105_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeZ'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeZ']

bodipy_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeX'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeX']
bodipy_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeY'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeY']
bodipy_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeZ'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeZ']

sca1_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeX'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeX']
sca1_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeY'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeY']
sca1_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeZ'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeZ']

enmc_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeX'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeX']
enmc_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeY'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeY']
enmc_img['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeZ'] = f['/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0'].attrs['ImageSizeZ']

mk_img['/DataSetInfo/Image'].attrs['X'] = f['/DataSetInfo/Image'].attrs['X']
mk_img['/DataSetInfo/Image'].attrs['Y'] = f['/DataSetInfo/Image'].attrs['Y']
mk_img['/DataSetInfo/Image'].attrs['Z'] = f['/DataSetInfo/Image'].attrs['Z']
cd105_img['/DataSetInfo/Image'].attrs['X'] = f['/DataSetInfo/Image'].attrs['X']
cd105_img['/DataSetInfo/Image'].attrs['Y'] = f['/DataSetInfo/Image'].attrs['Y']
cd105_img['/DataSetInfo/Image'].attrs['Z'] = f['/DataSetInfo/Image'].attrs['Z']
bodipy_img['/DataSetInfo/Image'].attrs['X'] = f['/DataSetInfo/Image'].attrs['X']
bodipy_img['/DataSetInfo/Image'].attrs['Y'] = f['/DataSetInfo/Image'].attrs['Y']
bodipy_img['/DataSetInfo/Image'].attrs['Z'] = f['/DataSetInfo/Image'].attrs['Z']
sca1_img['/DataSetInfo/Image'].attrs['X'] = f['/DataSetInfo/Image'].attrs['X']
sca1_img['/DataSetInfo/Image'].attrs['Y'] = f['/DataSetInfo/Image'].attrs['Y']
sca1_img['/DataSetInfo/Image'].attrs['Z'] = f['/DataSetInfo/Image'].attrs['Z']
enmc_img['/DataSetInfo/Image'].attrs['X'] = f['/DataSetInfo/Image'].attrs['X']
enmc_img['/DataSetInfo/Image'].attrs['Y'] = f['/DataSetInfo/Image'].attrs['Y']
enmc_img['/DataSetInfo/Image'].attrs['Z'] = f['/DataSetInfo/Image'].attrs['Z']

mk_img['/DataSetInfo/Image'].attrs['ExtMax0'] = f['/DataSetInfo/Image'].attrs['ExtMax0']
mk_img['/DataSetInfo/Image'].attrs['ExtMax1'] = f['/DataSetInfo/Image'].attrs['ExtMax1']
mk_img['/DataSetInfo/Image'].attrs['ExtMax2'] = f['/DataSetInfo/Image'].attrs['ExtMax2']
cd105_img['/DataSetInfo/Image'].attrs['ExtMax0'] = f['/DataSetInfo/Image'].attrs['ExtMax0']
cd105_img['/DataSetInfo/Image'].attrs['ExtMax1'] = f['/DataSetInfo/Image'].attrs['ExtMax1']
cd105_img['/DataSetInfo/Image'].attrs['ExtMax2'] = f['/DataSetInfo/Image'].attrs['ExtMax2']
bodipy_img['/DataSetInfo/Image'].attrs['ExtMax0'] = f['/DataSetInfo/Image'].attrs['ExtMax0']
bodipy_img['/DataSetInfo/Image'].attrs['ExtMax1'] = f['/DataSetInfo/Image'].attrs['ExtMax1']
bodipy_img['/DataSetInfo/Image'].attrs['ExtMax2'] = f['/DataSetInfo/Image'].attrs['ExtMax2']
sca1_img['/DataSetInfo/Image'].attrs['ExtMax0'] = f['/DataSetInfo/Image'].attrs['ExtMax0']
sca1_img['/DataSetInfo/Image'].attrs['ExtMax1'] = f['/DataSetInfo/Image'].attrs['ExtMax1']
sca1_img['/DataSetInfo/Image'].attrs['ExtMax2'] = f['/DataSetInfo/Image'].attrs['ExtMax2']
enmc_img['/DataSetInfo/Image'].attrs['ExtMax0'] = f['/DataSetInfo/Image'].attrs['ExtMax0']
enmc_img['/DataSetInfo/Image'].attrs['ExtMax1'] = f['/DataSetInfo/Image'].attrs['ExtMax1']
enmc_img['/DataSetInfo/Image'].attrs['ExtMax2'] = f['/DataSetInfo/Image'].attrs['ExtMax2']

f.close()
mk_img.close()
cd105_img.close()
bodipy_img.close()
sca1_img.close()
enmc_img.close()