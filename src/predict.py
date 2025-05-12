import numpy as np
import tensorflow as tf
from datetime import datetime


from data_utils.data_preprocess import *
from data_utils.data_dicts import image_dict_ref
from data_utils.create_ims import add_ims_metadata



# For 3D data since creating an image is very large right now, we're going
# to do a sliding window, collect the TPR and FPR and take an average
def predict_and_plot(model, parameters, sliding_window_size,downsample = 0,verbose = 1000):
    
    img_dict = image_dict_ref[parameters['IMAGE_SET']]
    img_dir = parameters['IMG_DIR'] + img_dict['fn']
    training_images = img_dict['training_images']
    test_image = img_dict['test_image']
    
    ### Prediction on a single image
    img_list = importImages(parameters['IMG_DIR'],
                            parameters['INPUT_CHANNEL_NAMES'],
                            parameters['TARGET_NAMES'],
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

    # Plot results
    path = parameters['PATH']


    starting_target_pixel = (0, 0, 0)
    t_depth, t_height, t_width = img['mask'][0].shape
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

    f = h5py.File(os.path.join(path, 'image-predicted-pred-ch-only.ims'), 'w')
    ds_shape = (t_depth//ds, t_height//ds, t_width//ds, nchannels)
    ds_img_pred = add_ims_metadata(f, ds_shape, compression='gzip', compression_opts = 4, dx=0.1, dz=0.25)


    for di in range(n_deep):
        for hi in range(n_high):
            for wi in range(n_wide):

                # Set starting pixel for the window
                starting_target_pixel = (di * slide_d, hi * slide_h, wi * slide_w)
                starting_pixels = getStartingPixels(starting_target_pixel, [input_dim, target_dim])
                img_x,img_y = read_image_from_reference(img, starting_pixels, [input_dim, target_dim])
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

    del ds_img_pred


    
    target_names = parameters['TARGET_NAMES']
    if type(target_names) is tuple or type(target_names) is list:
        target_names = '_'.join(target_names)
    
    input_names = parameters['INPUT_CHANNEL_NAMES']
    if type(input_names) is tuple or type(input_names) is list:
        input_names = '_'.join(input_names)
    
        
    # Append/Create CSV
    try: parameters['SCENARIO_ID']
    except KeyError: parameters['SCENARIO_ID'] = target_names

    csv_fn = parameters['RESULT_DIR'] + parameters['SCENARIO_ID'] + '_results.csv'
    if not os.path.isfile(csv_fn):
        # write headers
        with open(csv_fn, 'a') as f:
            f.write('model, result_id, image_set, target_ch, input_chs')
    
    with open(csv_fn, 'a') as f:
        params = (parameters['MODEL'],
                  parameters['RESULT_NAME'],
                  parameters['IMAGE_SET'],
                  target_names,
                  input_names)
        f.write('\n' + ', '.join(params))
