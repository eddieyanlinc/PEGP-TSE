import numpy as np
from scipy.spatial import cKDTree


def reconstruct(coords, observations, dt, dx, *, space_width=300., time_width=60.,
                free_wave=22.2, congested_wave=-4.17, transition=16.7, width=5.56):
    if min(space_width,time_width,free_wave,width)<=0 or congested_wave>=0:
        raise ValueError('Invalid ASM propagation speed or filter width')
    seen=np.isfinite(observations).all(-1)
    values=observations[seen]
    points=coords.reshape(-1,2)*[dt,dx]
    def smooth(wave):
        time,space=points.T
        shifted=np.column_stack(((time-space/wave)/time_width,space/space_width))
        data=shifted[seen.ravel()]
        tree=cKDTree(data)
        output=np.empty((len(points),2))
        for i,query in enumerate(shifted):
            nearest=tree.query(query,p=1)[0]
            ids=tree.query_ball_point(query,nearest+8.,p=1)
            distances=np.abs(data[ids]-query).sum(1)
            weights=np.exp(-(distances-distances.min()))
            output[i]=weights @ values[ids]/weights.sum()
        return output
    free,congested=smooth(free_wave),smooth(congested_wave)
    mixing=.5*(1+np.tanh((transition-np.minimum(free[:,1],congested[:,1]))/width))
    return (free+(congested-free)*mixing[:,None]).reshape(observations.shape)
