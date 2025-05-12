"""
To get intermediate arrays of the UNet for interpretation of learned features
"""
import os, json
from tensorflow.keras import optimizers

from data_utils.image_generators import *
from data_utils.utils import *
from data_utils.data_dicts import *
from nn.loss import losses
from src.predict import *
#os.environ["CUDA_VISIBLE_DEVICES"]="0" # Select from 0, 1, 2, 3

img_name = '210220KK_st1_unproc'
output_file = './results3D/interoutputs_' + img_name + '.h5'
starting_target_pixel = (0,3200+558-1,13000+254-1)


img_dir = './data/3D/' + img_name + '.hdf5'

# Prediction weights
json_fn = './results3D/mk_depth_full/params.json'
model_weights_fn = './results3D/mk_depth_full/mk_depth_full_weights.h5'
with open(json_fn) as f:
    parameters = json.load(f)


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


class ImageGeneratorZeros(utils.Sequence):
    def __init__(self, input_dim, target_dim, batch_size, parameters):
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
    
    
img_gen = ImageGeneratorZeros(input_dim, target_dim,batch_size = 1,parameters = parameters)
model.fit(img_gen,steps_per_epoch=1,epochs=0)


model.load_weights(model_weights_fn)


#img_dict =  [img_name]
#test_image = img_dict['test_image']
test_image = [img_name]


### Prediction on a single image
img_list = importInputs(img_dir,
                        parameters['INPUT_CHANNEL_NAMES'],
                        test_image)
input_dim = parameters["INPUT_DIM"]
target_dim = parameters["TARGET_DIM"]

nchannels = parameters['MODEL_ARGS']['NCLASSES']

img = img_list[0]

input_transformation = None
mask_threshold=parameters['MASK_THRESHOLD']
min_img_cutoff = parameters['MIN_IMG_CUTOFF']
standardize = parameters['STANDARDIZE_DATA']


# Plot results
# Set starting pixel for the window

img_x = loadInputs(img, starting_target_pixel,
                    input_dim, target_dim,
                    min_img_cutoff = min_img_cutoff,
                    augment=False,standardize=standardize,
                    input_transformation=input_transformation)



y_pred = model.predict(np.expand_dims(img_x[0],0))[0,:,:,:,:]

# Manually run through prediction
x1 = img_x

dconvs = [model.unet.downconvs[0](x1)]
pools = [model.unet.maxpools[0](dconvs[0])]


# Down Sampling Side - Intermediate Blocks
for i in range(1,model.unet.depth-1):
    dconvs+=[model.unet.downconvs[i](pools[i-1])]
    pools+=[model.unet.maxpools[i](dconvs[i])]

# Last layer has dropout first
dconvs+=[model.unet.downconvs[model.unet.depth-1](pools[model.unet.depth-2])]
drop1 = model.unet.drop1(dconvs[model.unet.depth-1])
pools+=[model.unet.maxpools[model.unet.depth-1](drop1)]

# Middle - Final Block
dconv_final = model.unet.final_downconv(pools[model.unet.depth-1])
drop2 = model.unet.drop2(dconv_final)

# Upsampling - 1st Block
tconvs = [model.unet.upsamps[0](drop2)]
concats = [stitch3D(dconvs[model.unet.depth-1], tconvs[0], axis=model.unet.axis)]
uconvs = [model.unet.upconvs[0](concats[0])]

# Upsampling - All later blocks
for i in range(1,model.unet.depth):
    tconvs+=[model.unet.upsamps[i](uconvs[i-1])]
    concats+=[stitch3D(dconvs[model.unet.depth-i-1], tconvs[i], axis=model.unet.axis)]
    uconvs+=[model.unet.upconvs[i](concats[i])]

# Segmentation
logits = model.unet.seg_classes(uconvs[model.unet.depth-1])

# Return sigmoid / softmax depending on outputs
y_pred =  model.ChannelAct(logits)



# Save
f = h5py.File(output_file, 'w')
f.create_dataset('input', data = img_x,compression='gzip', compression_opts = 9)

f.create_group('dconvs')
for i in range(len(dconvs)):
    f.create_dataset('dconvs/layer_'+str(i), data = dconvs[i], compression='gzip', compression_opts = 9)

f.create_group('pools')
for i in range(len(pools)):
    f.create_dataset('pools/layer_'+str(i), data = pools[i], compression='gzip', compression_opts = 9)

f.create_group('dropout')
f.create_dataset('dropout/drop1', data = drop1, compression='gzip', compression_opts = 9)
f.create_dataset('dropout/drop2', data = drop2, compression='gzip', compression_opts = 9)

f.create_dataset('dconv_final', data = dconv_final, compression='gzip', compression_opts = 9)

f.create_group('tconvs')
for i in range(len(tconvs)):
    f.create_dataset('tconvs/layer_'+str(i), data = tconvs[i], compression='gzip', compression_opts = 9)

f.create_group('uconvs')
for i in range(len(uconvs)):
    f.create_dataset('uconvs/layer_'+str(i), data = uconvs[i], compression='gzip', compression_opts = 9)

f.create_dataset('logits', data = logits, compression='gzip', compression_opts = 9)

f.create_dataset('output', data = y_pred, compression='gzip', compression_opts = 9)

f.close()