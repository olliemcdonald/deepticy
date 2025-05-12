from tensorflow import concat, shape

def stitch(xl, xs, axis=-1):
    if axis==-1:
        h1 = shape(xl)[1]
        h2 = shape(xl)[2]
        l1 = shape(xs)[1]
        l2 = shape(xs)[2]

        o1 = (h1 - l1)//2
        o2 = (h2 - l2)//2
        x_sliced = xl[:,o1:(h1-o1),o2:(h2-o2),:]
    else:
        h2 = shape(xl)[2]
        h2 = shape(xl)[3]
        l2 = shape(xs)[2]
        l3 = shape(xs)[3]

        o1 = (h2 - l2)//2
        o2 = (h3 - l3)//2
        x_sliced = xl[:,:,o1:(h1-o1),o2:(h2-o2)]

    return concat([x_sliced, xs], axis=axis)

def stitch3D(xl, xs, axis=-1):
    if axis==-1:
        h1 = shape(xl)[1]
        h2 = shape(xl)[2]
        h3 = shape(xl)[3]
        l1 = shape(xs)[1]
        l2 = shape(xs)[2]
        l3 = shape(xs)[3]

        o1 = (h1 - l1)//2
        o2 = (h2 - l2)//2
        o3 = (h3 - l3)//2
        x_sliced = xl[:,o1:(h1-o1),o2:(h2-o2),o3:(h3-o3),:]
    else:
        h2 = shape(xl)[2]
        h3 = shape(xl)[3]
        h4 = shape(xl)[4]
        l2 = shape(xs)[2]
        l3 = shape(xs)[3]
        l4 = shape(xs)[4]
        

        o1 = (h2 - l2)//2
        o2 = (h3 - l3)//2
        o3 = (h4 - l4)//2
        x_sliced = xl[:,:,o1:(h1-o1),o2:(h2-o2),o3:(h3-o3)]

    return concat([x_sliced, xs], axis=axis)



"""
### This stitch didn't work in Graph Execution
def stitch(xl, xs, axis=-1):
    if axis==-1:
        h0, h1, h2, h3 = shape(xl)
        l0, l1, l2, l3 = shape(xs)

        o1 = (h1 - l1)//2
        o2 = (h2 - l2)//2
        x_sliced = xl[:,o1:(h1-o1),o2:(h2-o2),:]
    else:
        h0, h1, h2, h3 = shape(xl)
        l0, l1, l2, l3 = shape(xs)

        o1 = (h2 - l2)//2
        o2 = (h3 - l3)//2
        x_sliced = xl[:,:,o1:(h1-o1),o2:(h2-o2)]

    return tf.concat([x_sliced, xs], axis=axis)
"""
