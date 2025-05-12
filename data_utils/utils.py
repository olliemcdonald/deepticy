""" Utility functions for getting dimensions, cropping, filling in, etc."""
from numpy import array, clip

def getImageDim(img):
    """
    Samples a random image from the list and returns
    the image and its dimensions
    """
    img_dim = img['input'][0].shape
    return img_dim


def getStartingPixels(startingPixel, dims_list):
    """
    Given a sampling dimension get the starting pixels to
    crop from for all images
    sample_dim: dimension of space to sample from
    dim_list: list containing dimensions of inputs
    startingPixel: pixel to start from for innermost dimension
    returns list of tuples for mask, inner, and outer (if necessary) starting pixels
    """
    z0, y0, x0 = startingPixel
    z = [z0 - (xi[0] - dims_list[0][0])//2 for xi in dims_list]
    y = [y0 - (xi[1] - dims_list[0][1])//2 for xi in dims_list]
    x = [x0 - (xi[2] - dims_list[0][2])//2 for xi in dims_list]
    return [(z[i],y[i],x[i]) for i in range(len(x))]


    
def left_img_size(depth, lo_img_size, conv_filter_size = 3):
    """
    Find size of inputs for image
    Inputs:
    depth: number of downsampling layers
    lo_img_size: size of image after last downsampling in UNet
    conv_filter_size: size of convolution filters
    """
    def f(x):
        return [2 * (x[i] + (conv_filter_size[i] - 1)) for i,_ in enumerate(conv_filter_size)]
    
    x = lo_img_size
    for _ in range(depth):
        x = f(x)
        
    return x

def right_img_size(depth, low_img_size, conv_filter_size = (3,3,3)):
    """
    Find size of outputs for image
    Inputs:
    depth: number of downsampling layers
    lo_img_size: size of image after last downsampling in UNet
    conv_filter_size: size of convolution filters
    """
    def f(x):
        return [2 * (x[i] - (conv_filter_size[i] - 1)) for i,_ in enumerate(conv_filter_size)]
    
    # account for first decrease for middle convolutions
    x = [low_img_size[i] - 2 * (conv_filter_size[i] - 1) for i,_ in enumerate(conv_filter_size)]
    for _ in range(depth):
        x = f(x)
        
    return x


def get_img_dimensions(depth, low_img_size = (8,8,8), conv_filter_size = (3,3,3), padding=False):
    """
    Returns a tuple containing the input and output image sizes
    Inputs:
    depth: number of downsampling layers
    lo_img_size: size of image after last downsampling in UNet
    conv_filter_size: size of convolution filters
    """
    depth = depth - 1
    if padding:
        return ([low_img_size[i] * 2**depth for i,_ in enumerate(low_img_size)],
                [low_img_size[i] * 2**depth for i,_ in enumerate(low_img_size)])
    else:
        return (left_img_size(depth, low_img_size, conv_filter_size),
                right_img_size(depth, low_img_size, conv_filter_size))


def fill_crop(img, pos, crop):
  '''
  Fills `crop` with values from `img` at `pos`, 
  while accounting for the crop being off the edge of `img`.
  *Note:* negative values in `pos` are interpreted as-is, not as "from the end".
  '''
  img_shape, pos, crop_shape = array(img.shape), array(pos), array(crop.shape),
  end = pos+crop_shape
  # Calculate crop slice positions
  crop_low = clip(0 - pos, a_min=0, a_max=crop_shape)
  crop_high = crop_shape - clip(end-img_shape, a_min=0, a_max=crop_shape)
  crop_slices = (slice(low, high) for low, high in zip(crop_low, crop_high))
  # Calculate img slice positions
  pos = clip(pos, a_min=0, a_max=img_shape)
  end = clip(end, a_min=0, a_max=img_shape)
  img_slices = (slice(low, high) for low, high in zip(pos, end))
  crop[tuple(crop_slices)] = img[tuple(img_slices)]

    

# Deprecated
def left_img_size_depr(depth, lo_img_size = 32, conv_filter_size = 3):
    """
    Find size of inputs for image
    Inputs:
    depth: number of downsampling layers
    lo_img_size: size of image after last downsampling in UNet
    conv_filter_size: size of convolution filters
    """
    def f(x):
        return 2 * (x + (conv_filter_size - 1))
    
    x = lo_img_size
    for _ in range(depth):
        x = f(x)
        
    return x

# Deprecated
def right_img_size_depr(depth, low_img_size, conv_filter_size = 3):
    """
    Find size of outputs for image
    Inputs:
    depth: number of downsampling layers
    lo_img_size: size of image after last downsampling in UNet
    conv_filter_size: size of convolution filters
    """
    def f(x):
        return 2 * (x - (conv_filter_size - 1))
    
    x = low_img_size - 2 * (conv_filter_size - 1) # account for first decrease for middle convolutions
    for _ in range(depth):
        x = f(x)
        
    return x

# Deprecated
def get_img_dimensions_depr(depth, low_img_size = 32, conv_filter_size = 3, padding=False):
    """
    Returns a tuple containing the input and output image sizes
    Inputs:
    depth: number of downsampling layers
    lo_img_size: size of image after last downsampling in UNet
    conv_filter_size: size of convolution filters
    """
    depth = depth - 1
    if padding:
        return (low_img_size * 2**depth, low_img_size * 2**depth)
    else:
        return (left_img_size(depth, low_img_size, conv_filter_size),
                right_img_size(depth, low_img_size, conv_filter_size))
    
    