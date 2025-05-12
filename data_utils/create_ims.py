"""
Functions to create Imaris files
"""
import numpy as np
import h5py

def add_ims_metadata(h5_file,
                     ds_shape,
                     compression='gzip',
                     compression_opts = 4,
                     dx=0.1, dz=0.25):
    """
    Given an ims (hdf5 with .ims extension), adds necessary metadata to be read
    by Imaris (or FIJI) based on the specified size. Then creates the necessary
    tensors for images for each desired channel.
    Args:
        h5_file: hdf5 file from h5py with write permissions
        ds_shape: shape of tensor (z, y, x, channels)
        compression/compression opts: not sure if Imaris can read other compression levels
                                    but giving the option in case it does
        dx: factor to calculate true size in x/y direction (true dim is number of x pixels times dx)
        dz: factor to calculate true size in z direction (true dim is number of z pixels times dz)
    Returns:
        The h5_file is modified in place, but return an array consisting of pointers to each
        of the channels' datasets/tensors at
        '/DataSet/ResolutionLevel 0/TimePoint 0/Channel {c}/Data'
    """
    assert compression in (None, 'gzip', 'lzf', 'szip'), 'Unknown compression type'
    
    nz = ds_shape[0]
    ny = ds_shape[1]
    nx = ds_shape[2]
    nc = ds_shape[3]
    nt = 1
    
    
    GROUPS = [
        'DataSetInfo',
        'Thumbnail',
        'DataSetTimes',
        'DataSetInfo/Imaris',
        'DataSetInfo/Image',
        'DataSetInfo/TimeInfo'
    ]

    ATTRS = [
        ('/', ('ImarisDataSet', 'ImarisDataSet')),
        ('/', ('ImarisVersion', '5.5.0')),
        ('/', ('DataSetInfoDirectoryName', 'DataSetInfo')),
        ('/', ('ThumbnailDirectoryName', 'Thumbnail')),
        ('/', ('DataSetDirectoryName', 'DataSet')),
        ('DataSetInfo/Imaris', ('Version', '8.0')),
        #('DataSetInfo/Imaris', ('ThumbnailMode', 'thumbnailMIP')),
        #('DataSetInfo/Imaris', ('ThumbnailSize', thumbsize)),
        ('DataSetInfo/Image', ('X', nx)),
        ('DataSetInfo/Image', ('Y', ny)),
        ('DataSetInfo/Image', ('Z', nz)),
        ('DataSetInfo/Image', ('NumberOfChannels', nc)),
        ('DataSetInfo/Image', ('Noc', nc)),
        ('DataSetInfo/Image', ('Unit', 'um')),
        ('DataSetInfo/Image', ('Description', 'description not specified')),
        ('DataSetInfo/Image', ('MicroscopeModality', '',)),
        ('DataSetInfo/Image', ('RecordingDate', '2018-05-24 20:36:07.000')),
        ('DataSetInfo/Image', ('Name', 'name not specified')),
        ('DataSetInfo/Image', ('ExtMin0', '0')),
        ('DataSetInfo/Image', ('ExtMin1', '0')),
        ('DataSetInfo/Image', ('ExtMin2', '0')),
        ('DataSetInfo/Image', ('ExtMax0', nx * dx)),
        ('DataSetInfo/Image', ('ExtMax1', ny * dx)),
        ('DataSetInfo/Image', ('ExtMax2', nz * dz)),
        ('DataSetInfo/Image', ('LensPower', '63x')),
        ('DataSetInfo/TimeInfo', ('DatasetTimePoints', nt)),
        ('DataSetInfo/TimeInfo', ('FileTimePoints', nt)),
    ]
    
    COLORS = ('0 1 0', '1 0 1', '1 1 0', '0 0 1')
    
    for c in range(nc):
        grp = 'DataSetInfo/Channel %s' % c
        GROUPS.append(grp)
        ATTRS.append((grp, ('ColorOpacity', 1)))
        ATTRS.append((grp, ('ColorMode', 'BaseColor')))
        ATTRS.append((grp, ('Color', COLORS[c % len(COLORS)])))
        ATTRS.append((grp, ('GammaCorrection', 1)))
        ATTRS.append((grp, ('ColorRange', '0 255')))
        ATTRS.append((grp, ('Name', 'Channel %s' % c)))
        # ATTRS.append(grp, ('LSMEmissionWavelength', 0))
        # ATTRS.append(grp, ('LSMExcitationWavelength', ''))
        # ATTRS.append(grp, ('Description', '(description not specified)'))

    m, s = divmod(0, 60)
    h, m = divmod(m, 60)
    strr = '2018-05-24 {:02d}:{:02d}:{:02d}.000'.format(h, m, s)
    ATTRS.append(('DataSetInfo/TimeInfo', ('TimePoint{}'.format(1), strr)))

    for grp in GROUPS:
        h5_file.create_group(grp)

    for grp, (key, value) in ATTRS:
        h5_file[grp].attrs.create(key, np.frombuffer(str(value).encode('ASCII'), dtype='S1')) 

    # add data
    fmt = '/DataSet/ResolutionLevel 0/TimePoint 0/Channel {c}/'
    # Create blank datasets first then fill in chunks
    ims_ds = []
    for c in range(nc):
        grp = h5_file.create_group(fmt.format(c=c))
        ds = grp.create_dataset('Data', dtype='uint8', shape = (nz,ny,nx), compression=compression, compression_opts=compression_opts)
        #ds = grp.create_dataset('Data', dtype='float32', shape = (nz,ny,nx), compression=compression, compression_opts=compression_opts)
        ims_ds += [ds]

        grp.attrs.create('ImageSizeX', np.frombuffer(str(nx).encode('ASCII'), dtype='S1'))
        grp.attrs.create('ImageSizeY', np.frombuffer(str(ny).encode('ASCII'), dtype='S1'))
        grp.attrs.create('ImageSizeZ', np.frombuffer(str(nz).encode('ASCII'), dtype='S1'))
    
    return ims_ds
