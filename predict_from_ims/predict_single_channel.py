"""
Prediction of a test image (specified) given a model

Arguments:
    results_dir: higher level directory containing subdirectories for each model result/weights
    weights_fn: weights file directory and name (weights file at <results_folder>/<file>/<file>.h5>)
    test_image: name image file to predict with (an hdf5 file)
"""

import os, sys, json
from tensorflow.keras import optimizers

from data_utils.data_preprocess import *
from data_utils.prediction_preprocess import *
from data_utils.utils import *
from data_utils.data_dicts import *
from data_utils.create_ims import add_ims_metadata
from nn.loss import losses
from src.predict import *
os.environ["CUDA_VISIBLE_DEVICES"]=sys.argv[4] # Select from 0, 1, 2, 3

import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
  tf.config.experimental.set_memory_growth(gpu, True)


# Arguments:
# 1: weights_filepath - path to the actual weights file
# 2: img_filepath - path to the image .hdf5 file to predict on
# 3: output_file - file path of output .ims file

weights_filepath = sys.argv[1] #'./results3D/bodipy_weights.h5'
model_weights_fn = weights_filepath.split("/")[-1]
results_folder = '/'.join(weights_filepath.split("/")[0:-1]) + '/'

img_filepath = sys.argv[2] # './data/3D/vasc/210320KK_st7.hdf5'
test_image = img_filepath.split("/")[-1] #'210320KK_st7.hdf5' #"190429KK_st6.hdf5"#'210320KK_st7.hdf5'
img_dir = '/'.join(img_filepath.split("/")[0:-1]) + '/'

output_file = sys.argv[3]
output_file = output_file + '.img' if img_filepath.split(".")[-1] == '.ims' else output_file

json_fn = results_folder + 'params.json'

with open(json_fn) as f:
    parameters = json.load(f)


try:
    img_dir
except NameError:
    img_dir = parameters['IMG_DIR'] 


sliding_window_size=parameters['IMG_DIMS']
verbose=100
downsample=0


input_dim = tuple(parameters["INPUT_DIM"])
target_dim = tuple(parameters["TARGET_DIM"])
target_names = parameters['TARGET_NAMES']
## custom loss function definition
myloss = loss_fn_dict_ref[parameters['LOSS_FUNCTION']]
try:
    my_loss = myloss(parameters['LOSS_ARGS'])
except KeyError:
    my_loss = myloss()

## Model Definition
model_arch = model_ref[parameters["MODEL"]]
model = model_arch(parameters = parameters["MODEL_ARGS"])

model.compile(optimizer=optimizers.Adam(lr=0.0001, beta_1=0.9, beta_2=0.999),
              loss=my_loss, metrics=['accuracy'])

    
    
img_gen = ImageGeneratorZeros(input_dim, target_dim,
                                   batch_size = 1,
                                   parameters = parameters)

model.fit(img_gen,
          steps_per_epoch=0,
          epochs=0)


model.load_weights(weights_filepath)



### Prediction on a single image
img_list = importInputs(img_dir,
                        parameters['INPUT_CHANNEL_NAMES'],
                        test_image)
input_dim = parameters["INPUT_DIM"]
target_dim = parameters["TARGET_DIM"]

nchannels = parameters['MODEL_ARGS']['NCLASSES']

normalize = parameters['STANDARDIZE_DATA']

img = img_list[0]

try:
    input_transformation = parameters['INPUT_TRANSFORMATION']
except KeyError:
    input_transformation = None

try:
    output_transformation = parameters['OUTPUT_TRANSFORMATION']
except KeyError:
    output_transformation = None

if sliding_window_size is None:
    sliding_window_size = target_dim

starting_target_pixel = (0, 0, 0)
t_depth, t_height, t_width = img['input'][0].shape
slide_d, slide_h, slide_w = sliding_window_size
n_deep, n_high, n_wide = ((t_depth - target_dim[0]) // slide_d + 1,
                          (t_height - target_dim[1]) // slide_h + 1,
                          (t_width - target_dim[2]) // slide_w + 1)

if np.mod(t_depth, slide_d) != 0:
    n_deep += 1
if np.mod(t_height, slide_h) != 0:
    n_high += 1
if np.mod(t_width, slide_w) != 0:
    n_wide += 1


starting_pixels = []
if verbose:
    print("Predicting " + str(n_deep * n_wide * n_high) + " cubes...")

n_iter = 0


if downsample:
    ds=downsample
else:
    ds = 1

f = h5py.File(output_file, 'w')
ds_shape = (t_depth//ds, t_height//ds, t_width//ds, nchannels)
ds_img_pred = add_ims_metadata(f, ds_shape, compression='gzip', compression_opts = 4, dx=0.1, dz=0.25)


for di in range(n_deep):
    for hi in range(n_high):
        for wi in range(n_wide):

            # Set starting pixel for the window
            starting_target_pixel = (di * slide_d, hi * slide_h, wi * slide_w)
            starting_pixels = getStartingPixels(starting_target_pixel, [input_dim, target_dim])
            img_x = read_inputs_from_reference(img, starting_pixels, [input_dim, target_dim])
            # Need to normalize if part of process isn't included
            img_x = img_x.astype('float32')
            #img_y = img_y.astype('float32')
            if normalize:
                mean = img['input_mean']
                sd = img['input_sd']
                for k in range(len(mean)):
                    img_x[:,:,:,k] = np.clip(np.multiply(img_x[:,:,:,k], 0.1 / sd[k], dtype = np.float32) + (0.5 - 0.1 / sd[k] * mean[k]), 0.0, 1.0)
            else:
                img_x = img_x / 255.0

            #img_y = img_y / 255.0

            y_pred = model.predict(np.expand_dims(img_x,0))[0,:,:,:,:]


            ###################
            # Methods to downsample with Max Pooling
            if downsample:
                y_pred = tf.nn.max_pool3d(np.expand_dims(y_pred,0), (ds,ds,ds),(ds,ds,ds),padding="SAME").numpy()[0,:,:,:,:]


            # Save to h5 file

            # Get dimensions of image to crop in case of overhang
            from_z = (di * slide_d//ds)
            to_z = np.min((di*slide_d//ds + slide_d//ds,ds_shape[0]))
            size_z = to_z - from_z
            from_y = (hi * slide_h//ds)
            to_y = np.min((hi*slide_h//ds + slide_h//ds,ds_shape[1]))
            size_y = to_y - from_y
            from_x = (wi * slide_w//ds)
            to_x = np.min((wi*slide_w//ds + slide_w//ds,ds_shape[2]))
            size_x = to_x - from_x

            for c in range(ds_shape[3]):
                ds_img_pred[c][from_z:to_z, from_y:to_y, from_x:to_x] = np.round(y_pred[:size_z,:size_y,:size_x,c] * 255).astype('uint8')


            ###################

            n_iter+=1

            if verbose and n_iter%verbose == 0:
                print("Image " + str(n_iter) + " complete", flush = True)

        # Flush h5 file after going through each row
        f.flush()



f.close()
