"""
Preprocessing and data manipulation functions to sample, generate,
compress images and read them into memory. All functions related to training
side.
"""
import os
import numpy as np
from random import randint
import blosc
import h5py

from data_utils.utils import *
from data_utils.data_dicts import *
from tensorflow import convert_to_tensor
from tensorflow import float32
from tensorflow.keras import utils


# Import links to all images from list of filenames
def importImages(img_dir, input_names, target_names, training_images):
    '''
    Import all images and save into a list where each element of the list is a list of the images
    Takes the directory of images as input
    Args:
        img_dir: String of directory containing all images
        input_names: string of names for input/predictor markers
        target_names: string of names for output marker    
        training_images: list of image names to use for training
    Returns:
        img_list: list of dicts where each dict is for a specific image
    '''
    if not (isinstance(input_names, list) or isinstance(input_names, tuple)):
        input_names = [input_names]
    if not (isinstance(target_names, list) or isinstance(target_names, tuple)):
        target_names = [target_names]
    if not (isinstance(training_images, list) or isinstance(training_images, tuple)):
        training_images = [training_images]
        
    input_map = {ch:ch_ind for ch_ind,ch in enumerate(input_names)}
    target_map = {ch:ch_ind for ch_ind,ch in enumerate(target_names)}
    
    #f = h5py.File(img_dir, 'r')
    all_imgs = [x for x in training_images]
    img_list = []
    for i in all_imgs:
        f = h5py.File(img_dir + '/' + i, 'r')
        input_imgs = []
        input_mean = []
        input_sd = []
        target_mean = []
        target_sd = []
        for j in input_names:
            # NOTE: may want to include a check to make sure all input channels are in the trainings
            next_img = [f['/channels/' + j + '/data']]
            input_imgs = input_imgs + next_img
            # NOTE: these changes to "_nonzero" are for the cropped versions of picture and mean and sd  are E[X|X>0]
            input_mean = input_mean + [f['/channels/' + j + '/mean_nonzero'][()]]
            input_sd = input_sd + [f['/channels/' + j + '/sd_nonzero'][()]]
        
        target_imgs = []
        for j in target_names:
            next_img = [f['/channels/' + j + '/data']]
            target_imgs = target_imgs + next_img
            # NOTE: these changes to "_nonzero" are for the cropped versions of picture and mean and sd  are E[X|X>0]
            target_mean = target_mean + [f['/channels/' + j + '/mean_nonzero'][()]]
            target_sd = target_sd + [f['/channels/' + j + '/sd_nonzero'][()]]
        
        img_list = img_list + [{'input': input_imgs,
                                'mask': target_imgs, # Need to change if/when multichannel output
                                'input_map':input_map,
                                'target_map':target_map,
                                'input_mean':input_mean,
                                'input_sd':input_sd,
                                'target_mean':target_mean,
                                'target_sd':target_sd}]
    
    return(img_list)


### SAMPLING --------------------------------------

# Returns which image is sampled along with its dimenstions
def sampleImage(img_list):
    """
    Samples a random image from the list and returns
    the image and its dimensions
    Args:
        img_list: list of dicts for images
    Returns:
        img_num: number in list of sampled image
        getImageDim(img): true dimension of full image sampled
    """
    img_num = randint(0, len(img_list)-1)
    img = img_list[img_num]
    return img_num, getImageDim(img)

# Given a set of dimensions returns a random coordinate point
def sampleStartingPixel(sample_dim):
    """
    Given a sampling dimension get the starting pixels to
    crop from for the image
    Args:
        sample_dim: Sampling Dimension (region where the top-upper-left pixel can be)
    Returns:
        tuple where each element is a random integer corresponding to z,y,x dimensions
    """
    return randint(0, sample_dim[0]), randint(0, sample_dim[1]), randint(0, sample_dim[2])


def sampleImageAndLocation(img_list, target_dim):
    """
    Given the image list and target dimensions it will select a random coordinate
    location in the image to serve as the starting point for the target's
    top-upper-left pixel combines previous functions. Wraps previous functions
    Args:
        img_list: list of images
        target_dim: Actual dimensions of full image to get sample dimension from
    Returns:
        Image number in the list and the top-upper-left pixel for the sampled block
    """
    # Get image to slice from list of images
    img_num, img_dim = sampleImage(img_list)
    # Get dimensions for sampling region - cuts off right side
    sample_dim = np.maximum(np.subtract(img_dim, target_dim) - 1, np.zeros(np.array(img_dim).shape))
    target_starting_pixel = sampleStartingPixel(sample_dim)
    return img_num, target_starting_pixel


### READING IMAGE IN --------------------------------------------------------
def read_image_from_list(img_num, img_list, starting_pixels, dims_list):
    """
    Given an image number and list along with the list of starting pixels
    and dimensions for sizes, return a list of numpy arrays for the cropped
    images for each channel
    Args:
        img_num: image number in the img_list to sample
        img_list: list of image dicts (see above)
        starting_pixels: top-upper-left pixel that defines the corner of the block
                         to sample in the target image
        dims_list: 2 element list with 1st element is tuple for target block dimensions
                   and 2nd element is input block dimensions
    Returns:
        tuple with input tensor and target tensor
    """
    img = img_list[img_num]
    ##### MASK/TARGET
    # Crop and augment mask
    ch_list = []
    for ch in img['mask']:
        # Cropping images to size
        ch_zerod = np.empty(dims_list[0], 'uint8')
        fill_crop(ch, starting_pixels[0], ch_zerod)
        ch_list += [ch_zerod]
        
    # Stack all channels after "load" into numpy array
    target = np.stack(ch_list, axis=3)

    ##### INPUT
    ch_list = []
    for ch in img['input']:
        # Cropping images to size
        ch_zerod = np.empty(dims_list[1], 'uint8')
        fill_crop(ch, starting_pixels[1], ch_zerod)
        ch_list += [ch_zerod]
        
    # Stack all channels after "load" into numpy
    img_in = np.stack(ch_list, axis=3)

    return (img_in, target)

def read_image_from_reference(img, starting_pixels, dims_list):
    """
    Given an image and a list of starting pixels and dimensions for sizes, return
    a list of numpy arrays for the cropped images for each channel
    Args:
        img: the actual image (element in img_list from above)
        starting_pixels: top-upper-left pixel that defines the corner of the block
                         to sample in the target image
        dims_list: 2 element list with 1st element is tuple for target block dimensions
                   and 2nd element is input block dimensions
    Returns:
        tuple with input tensor and target tensor
    """
    ##### MASK/TARGET
    # Crop and augment mask
    ch_list = []
    for ch in img['mask']:
        # Cropping images to size
        ch_zerod = np.empty(dims_list[0], 'uint8')
        fill_crop(ch, starting_pixels[0], ch_zerod)
        ch_list += [ch_zerod]
        
    # Stack all channels after "load" into numpy array
    target = np.stack(ch_list, axis=3)

    ##### INPUT
    ch_list = []
    for ch in img['input']:
        # Cropping images to size
        ch_zerod = np.empty(dims_list[0], 'uint8')
        fill_crop(ch, starting_pixels[1], ch_zerod)
        ch_list += [ch_zerod]
        
    # Stack all channels after "load" into numpy
    img_in = np.stack(ch_list, axis=3)

    return (img_in, target)

 
def augment_orientation(img):
    """
    Randomizes the orientation of the input,output by randomly rotating and/or flipping
    Args:
        img: tuple of (input, target) numpy arrays
    Returns:
        tuple of flipped/rotated numpy arrays (input, target)
    """
    img_in = img[0]
    img_out = img[1]
    rot = randint(0,3)
    flip = randint(0,1)
    if(flip == 1):
        img_in = np.flip(img_in, axis=1)
        img_out = np.flip(img_out, axis=1)
    if(rot > 0):
        img_in = np.rot90(img_in, rot, axes=(1,2))
        img_out = np.rot90(img_out, rot, axes=(1,2))
    return np.ascontiguousarray(img_in),np.ascontiguousarray(img_out)

def random_brightness(img):
    """
    To do if necessary
    """
    return None

def random_contrast(img):
    """
    To do if necessary
    """
    return None


### COMPRESSION Methods-----------------------------------------------------
blosc.set_nthreads(1)
def compress(arr):
    """
    NOTE: For testing compression - can deprecate
    Wrapper to easily compress a numpy array based on pointer to the array
    """
    #c = blosc.compress_ptr(arr.__array_interface__['data'][0], arr.size, arr.dtype.itemsize, clevel=3,cname='lz4',shuffle=blosc.SHUFFLE)
    c = blosc.compress_ptr(arr.__array_interface__['data'][0], arr.size, arr.dtype.itemsize, clevel=9,cname='zstd',shuffle=blosc.SHUFFLE)
    return c

def decompress_new(c, shape):
    """
    NOTE: For testing compression - can deprecate
    Wrapper to easily decompress a numpy array based on pointer to the array and the desired shape
    NOTE: Can cause segfault if shape is incorrect
    """
    #array allocation takes most of the time
    arr=np.empty(shape,'uint8')
    blosc.decompress_ptr(c, arr.__array_interface__['data'][0])
    return arr

def decompress(c, *args, **kwargs):
    """
    NOTE: For testing compression - can deprecate
    Rewrite of above 2 functions to decompress either by preallocated array and modify in place
    or a given shape. Tries preallocated method first
    NOTE: Can cause segfault if shape of array is incorrect
    """
    ### NEEDS arr or shape argument
    # arr = numpy array to place decompressed data into
    # shape = shape of numpy array to allocate and return with decompressed data

    #array allocation takes most of the time
    arr = kwargs.get('arr', None)
    if arr is not None:
        blosc.decompress_ptr(c, arr.__array_interface__['data'][0])
        return None
    else:
        shape = kwargs.get('shape', None)
        arr=np.empty(shape,'uint8')
        blosc.decompress_ptr(c, arr.__array_interface__['data'][0])
        return arr

def decompress_pre(c,arr):
    """
    Wrapper to easily decompress a numpy array based on pointer to the array and a preallocated
    array (faster to modify in place than to create new array if running this process many times)
    and not keeping the array
    NOTE: Can cause segfault if shape of array is incorrect
    """
    blosc.decompress_ptr(c, arr.__array_interface__['data'][0])
    return arr

def compressImages(img, img_sampled):
    """
    Given a tuple (input, target) of numpy arrays corresponding to a sampled image tensor
    and the number/id for that image based on img_list element index, this function
    compresses both separately and returns a dict for later reference / saving
    Args:
        img: tuple of numpy arrays (input, target)
        img_sampled: number with respect to the image index in img_list (for later recall of means, etc.)
    """
    compr_in = blosc.compress_ptr(img[0].__array_interface__['data'][0], img[0].size, img[0].dtype.itemsize, clevel=9,cname='zstd',shuffle=blosc.SHUFFLE)
    compr_out = blosc.compress_ptr(img[1].__array_interface__['data'][0], img[1].size, img[1].dtype.itemsize, clevel=9,cname='zstd',shuffle=blosc.SHUFFLE)
    return {'img_num': img_sampled,
            'in': compr_in,
            'out': compr_out}

def decompressImages(compr_dict, arr_in, arr_out):
    """
    Uses decompress_pre to decompress the compressed input and target arrays to fit into
    preallocated arrays of correct size
    Args:
        compr_dict: dictionary with image number and compressed input and target images
        arr_in: preallocated numpy array for decompression of input
        arr_out: preallocated numpy array for decompression of target
    """
    decompress_pre(compr_dict['in'], arr_in)
    decompress_pre(compr_dict['out'], arr_out)
    return(compr_dict['img_num'])


### FULL PROCESS -----------------------------------------------------------

# Randomly samples an image, loads it into numpy, and compresses it for temporary storage
def sample_read_compress(img_list, dims_list, augment=True):
    """
    Wraps above functions to randomly sample an image, augment
    load it as numpy array, and compress it for temporary storage
    Additionally set to ignore when the block sampled is all 0's - somewhere along border
    """
    zero_flag = True
    while zero_flag:
        img_loc_sampled = sampleImageAndLocation(img_list, dims_list[1])
        starting_pixels = getStartingPixels(img_loc_sampled[1], dims_list)

        # import
        img_sample = read_image_from_list(img_loc_sampled[0], img_list, starting_pixels, dims_list)
	# if all values in both input and target are zero then rerun - switched to target only for MK
        #if((np.count_nonzero(img_sample[0]) + np.count_nonzero(img_sample[1])) == 0):
        if((np.count_nonzero(img_sample[1])) == 0):
            continue
        else:
            zero_flag = False
        if augment:
            img_sample = augment_orientation(img_sample)

    compr_sample = compressImages(img_sample, img_loc_sampled[0])        
    return compr_sample


### GENERATORS
# 4 options:
# 1.) Sample on the fly in the constructor and keep in list sample_list (contain option to save to disk too in constructor)
# 2.) Sample on the fly in the constructor and save to a folder, clearing memory. Load from disk at each __getitem__ call
# 3.) constructor loads all samples into memory from disk into sample_list
# 4.) Constructor sets up location of all files and loads at each __getitem__ call

# Generator that samples in the constructor and keeps in memory
class ImageGeneratorSampler(utils.Sequence):
    """
    Neural Network generator based on sampling and recalling from memory or disk

    Initialization of the generator sets all key parameters and samples data from
    the full size image to create a library of samples used for training. If a library
    is already created (given by load_file_dir), then ignores the sampling and
    sets up paths or import/decompression of all images.

    If stream is true then the data is streamed from disk when recalled rather than all the data
    loaded into memory which can get large for a lot of samples even though it's compressed in memory

    
    """
    def __init__(self, img_list, input_dim, target_dim, batch_size,
                 parameters, randomize=True, save_file_dir = None, load_file_dir = None, stream = False):
        # save_file_dir: if set, then saves the sampled images to the file under ./input and ./target
        # load_file_dir: use presampled, compressed files in ./input and ./target
        # stream: if True then loads on the fly from disc at each iteration rather than coming from a list
            
        try:
            self.augment = parameters['AUGMENT_DATA']
        except KeyError:
            self.augment = False
        try:
            self.normalize = parameters['STANDARDIZE_DATA']
        except KeyError:
            self.normalize = False
        
        self.mask_threshold = parameters['MASK_THRESHOLD']
        
        self.img_list = img_list
        self.ninputs = len(img_list[0]['input_map'])
        self.input_dim = input_dim
        self.ntargets = len(img_list[0]['target_map'])
        self.target_dim = target_dim
        self.batch_size = batch_size
        self.steps_per_epoch = parameters['STEPS_PER_EPOCH']
        self.tot_samples = self.batch_size * self.steps_per_epoch
        self.randomize = randomize
        self.load_file_dir = load_file_dir
        self.stream = stream
        
        # Preallocated arrays to pull data in - faster for decompression
        self.input_np = np.zeros((self.input_dim[0], self.input_dim[1], self.input_dim[2], self.ninputs), dtype = 'uint8')
        self.target_np = np.zeros((self.target_dim[0], self.target_dim[1], self.target_dim[2], self.ntargets), dtype = 'uint8')
        self.input_normed = np.empty((self.batch_size, self.input_dim[0], self.input_dim[1], self.input_dim[2], self.ninputs), dtype = 'float32')
        self.target_normed = np.empty((self.batch_size, self.input_dim[0], self.input_dim[1], self.input_dim[2], self.ntargets), dtype = 'float32')

        self.sample_list = [None] * self.tot_samples
        self.img_dict = {}

        self.gamma = 0.5 + np.random.rand(self.tot_samples, self.ninputs)
        #self.gamma = np.ones((self.tot_samples, self.ninputs))

        
        # If generating data (options 1,2)
        if load_file_dir is None:
            print("Generating Samples From Data")
            if save_file_dir is not None:
                self.load_file_dir = save_file_dir
                if not os.path.exists(save_file_dir+'/input'):
                    os.makedirs(save_file_dir+'/input')
                if not os.path.exists(save_file_dir+'/target'):
                    os.makedirs(save_file_dir+'/target')
                img_fn = open(save_file_dir+'/img_list.txt', 'w')

            for i in range(self.tot_samples):
                compr_sample = sample_read_compress(img_list, (self.input_dim, self.target_dim))

                if self.stream:
                    self.sample_list[i] = i
                    self.img_dict[str(i)] = compr_sample['img_num']
                else:
                    self.sample_list[i] = compr_sample

                if save_file_dir is not None:
                    img_fn.write(str(i) + ', ' + str(compr_sample['img_num']) + '\n')
                    img_fn.flush()
                    f_in = open(save_file_dir+'/input/'+str(i)+'.in', 'wb')
                    f_in.write(compr_sample['in'])
                    f_in.close()
                    f_out = open(save_file_dir+'/target/'+str(i)+'.out', 'wb')
                    f_out.write(compr_sample['out'])
                    f_out.close()
                    
                if np.mod(i+1, 10) == 0:
                    print(str(i+1) + ' of ' + str(self.tot_samples) + " images sampled", flush = True)

            if save_file_dir is not None:
                img_fn.close()
        else: # Using pre-sampled data
            # Need stream-from-disk and loaded-in-memory versions
            img_fn = open(load_file_dir+'/img_list.txt', 'r')
            self.img_dict = {img_array[0]:int(img_array[1]) for img_array in [x.rstrip().split(', ') for x in img_fn.readlines()]}
            
            if not self.stream:
                for i,img_nm in enumerate(self.img_dict):
                    with open(load_file_dir + '/input/' + str(img_nm) + '.in', 'rb') as fn:
                        compr_in = fn.read()
                    with open(load_file_dir + '/target/' + str(img_nm) + '.out', 'rb') as fn:
                        compr_out = fn.read()
                    self.sample_list[i] = {'in':compr_in, 'out':compr_out, 'img_num':self.img_dict[img_nm]}
            else:
                for i,img_nm in enumerate(self.img_dict):
                    self.sample_list[i] = img_nm
        
        if self.randomize:
            np.random.shuffle(self.sample_list)

        
    def __len__(self):
        return self.steps_per_epoch
    
    def on_epoch_end(self):
        if self.randomize:
            np.random.shuffle(self.sample_list)

    def __getitem__(self, idx):
        curr_sample_idx = [*range(idx * self.batch_size, (idx + 1) * self.batch_size)]
        
        if self.stream:
            curr_sample_list = []
            for i in curr_sample_idx:
                img_nm = self.sample_list[i]
                with open(self.load_file_dir + '/input/' + str(img_nm) + '.in', 'rb') as fn:
                    compr_in = fn.read()
                with open(self.load_file_dir + '/target/' + str(img_nm) + '.out', 'rb') as fn:
                    compr_out = fn.read()
                curr_sample_list+= [{'in':compr_in, 'out':compr_out, 'img_num':self.img_dict[str(img_nm)]}]
        else:
            curr_sample_list = [self.sample_list[i] for i in curr_sample_idx]
        
        for n,img_sampled in enumerate(curr_sample_list):

            img_number = decompressImages(img_sampled, self.input_np, self.target_np)
            # img_number is to reference the img
            # self.input_np is a (z,y,x,ch) numpy array uint8
            # self.target_np is a (z,y,x,ch) numpy array uint8
            gamma_adj = self.gamma[img_number,:]
            if self.normalize:
                mean = self.img_list[img_number]['input_mean']
                sd = self.img_list[img_number]['input_sd']
                for k in range(self.ninputs):
                    #self.input_normed[n,:,:,:,k] = np.clip(np.subtract(self.input_np[:,:,:,k], mean[k], dtype = np.float32) / sd[k] * 0.1 + 0.5, 0.0, 1.0) # slower
                    #self.input_normed[n,:,:,:,k] = np.clip(np.multiply(self.input_np[:,:,:,k], 0.1 / sd[k], dtype = np.float32) + (0.5 - 0.1 / sd[k] * mean[k]), 0.0, 1.0)
                    # Added random adjustment to gamma
                    self.input_normed[n,:,:,:,k] = np.power(np.clip(np.multiply(self.input_np[:,:,:,k], 0.1 / sd[k], dtype = np.float32) + (0.5 - 0.1 / sd[k] * mean[k]), 0.0, 1.0), gamma_adj[k])
                    # Don't locally normalize (makes areas with lot of zeros like edges of bone much whiter so not advised)
                    
            else:
                # added random adjustment to gamma of image
                for k in range(self.ninputs):
                    self.input_normed[n,:,:,:,k] = np.power(np.divide(self.input_np[:,:,:,k], 255.0, dtype = np.float32), gamma_adj[k])
                #self.input_normed[n,:,:,:,:] = np.divide(self.input_np, 255.0, dtype = np.float32)
            
            # Changed to test segmentation
            if self.mask_threshold > 0:
                self.target_normed[n,:,:,:,:] = (self.target_np > self.mask_threshold).astype(np.float32)
            else:
                self.target_normed[n,:,:,:,:] = np.divide(self.target_np, 255.0, dtype = np.float32)
            
        input_tensor = convert_to_tensor(self.input_normed, dtype = float32)
        target_tensor = convert_to_tensor(self.target_normed, dtype = float32)
        return input_tensor,target_tensor
