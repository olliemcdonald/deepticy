import numpy as np
from random import randint
import blosc
import h5py

from data_utils.data_preprocess import *

def importInputs(img_dir, input_names, training_images):
    '''
    Import all images and save into a list where each element of the list is a list of the images
    Takes the directory of images as input
    img_dir: String of directory containing all images
    input_names: string of names for input/predictor markers
    target_names: string of names for output marker    
    training_images: list of image names to use for training
    '''
    if not (isinstance(input_names, list) or isinstance(input_names, tuple)):
        input_names = [input_names]
    if not (isinstance(training_images, list) or isinstance(training_images, tuple)):
        training_images = [training_images]
        
    input_map = {ch:ch_ind for ch_ind,ch in enumerate(input_names)}
    
    #f = h5py.File(img_dir, 'r')
    all_imgs = [x for x in training_images]
    img_list = []
    for i in all_imgs:
        f = h5py.File(img_dir + '/' + i, 'r')
        input_imgs = []
        input_mean = []
        input_sd = []
        for j in input_names:
            # NOTE: may want to include a check to make sure all input channels are in the trainings
            next_img = [f['/channels/' + j + '/data']]
            input_imgs = input_imgs + next_img
            # NOTE: these changes to "_nonzero" are for the cropped versions of picture and mean and sd  are E[X|X>0]
            input_mean = input_mean + [f['/channels/' + j + '/mean_nonzero'][()]]
            input_sd = input_sd + [f['/channels/' + j + '/sd_nonzero'][()]]
        

        img_list = img_list + [{'input': input_imgs,
                                'input_map':input_map,
                                'input_mean':input_mean,
                                'input_sd':input_sd}]
    
    return(img_list)

def read_inputs_from_reference(img, starting_pixels, dims_list):
    ##### INPUT
    ch_list = []
    for ch in img['input']:
        # Cropping images to size
        ch_zerod = np.empty(dims_list[0], 'uint8')
        fill_crop(ch, starting_pixels[1], ch_zerod)
        ch_list += [ch_zerod]
        
    # Stack all channels after "load" into numpy
    img_in = np.stack(ch_list, axis=3)

    return img_in

# ImageGeneratorClass to initialize the right size model for the given
# input and output tensor sizes we initialize zero-tensors and
# "evaluate" the model with it as data.
class ImageGeneratorZeros(utils.Sequence):
    def __init__(self, input_dim, target_dim, batch_size, parameters):
    

        # Get dimensions of target and all scales of input
        dims_list = [target_dim]
        dims_list+=[input_dim]

        self.dims_list = dims_list
        if type(parameters['INPUT_CHANNEL_NAMES']) is list or type(parameters['INPUT_CHANNEL_NAMES']) is tuple:
            self.input_channels = len(parameters['INPUT_CHANNEL_NAMES'])
        else:
            self.input_channels = 1
        self.output_channels = parameters['MODEL_ARGS']['NCLASSES']
            
    def __len__(self):
        return 1

    def __getitem__(self, idx):
        
        img_output = np.zeros((1,self.dims_list[0][0],self.dims_list[0][1], self.dims_list[0][2], self.output_channels), dtype = 'float32')
        img_input = np.zeros((1,self.dims_list[0][0],self.dims_list[0][1], self.dims_list[0][2], self.input_channels), dtype = 'float32')
        
        return img_input, img_output