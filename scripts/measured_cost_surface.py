"""Descriptive min-cost interpolation on measured token/accuracy support only."""
import numpy as np
from scipy.spatial import Delaunay,QhullError
from scripts.audit_compare_study import require


def vertices(points):
    unique={}
    for row in points:
        x=float(row['full_generated_tokens']);y=float(row['accuracy']);z=float(row['gpu_usd_per_query'])*1000
        require(np.isfinite([x,y,z]).all() and x>0 and 0<=y<=1 and z>0,'Invalid measured cost observation')
        key=x,y
        if key not in unique or z<unique[key][2]:unique[key]=(x,y,z)
    require(len(unique)>=3,'Need at least three distinct measured coordinates')
    return np.array(list(unique.values()),float)


def geometry(v):
    xy=v[:,:2];lo=xy.min(0);scale=np.ptp(xy,axis=0)
    require((scale>0).all(),'Collinear/constant support has no two-dimensional surface')
    try:tri=Delaunay((xy-lo)/scale)
    except QhullError as exc:raise ValueError('Measured coordinates have no two-dimensional support') from exc
    return tri,lo,scale


def interpolate(v,query):
    v=np.asarray(v,float);q=np.asarray(query,float)
    require(q.ndim==2 and q.shape[1]==2 and np.isfinite(q).all(),'Invalid interpolation coordinates')
    tri,lo,scale=geometry(v);scaled=(q-lo)/scale;s=tri.find_simplex(scaled)
    result=np.full(len(q),np.nan);inside=s>=0
    if inside.any():
        transforms=tri.transform[s[inside]]
        bary=np.einsum('ijk,ik->ij',transforms[:,:2,:],scaled[inside]-transforms[:,2,:])
        w=np.c_[bary,1-bary.sum(1)]
        result[inside]=np.sum(v[tri.simplices[s[inside]],2]*w,axis=1)
    return result,tri


def diagnostic(points):
    v=vertices(points);geometry(v);records=[]
    for i in range(len(v)):
        remaining=np.delete(v,i,axis=0)
        try:pred,_=interpolate(remaining,v[i:i+1,:2]);value=float(pred[0]) if np.isfinite(pred[0]) else None
        except ValueError:value=None
        records.append(dict(tokens=float(v[i,0]),accuracy=float(v[i,1]),measured_min_cost_usd_per_1000=float(v[i,2]),
            leave_coordinate_out_prediction=value,absolute_error=None if value is None else abs(value-v[i,2])))
    errors=[r['absolute_error'] for r in records if r['absolute_error'] is not None]
    return dict(actual_configurations=len(points),distinct_token_accuracy_coordinates=len(v),
        duplicated_coordinates=len(points)-len(v),coordinate_rule='Minimum measured GPU cost at coincident coordinates; all original points remain visible.',
        interpolation_geometry='Delaunay in range-normalized token/accuracy coordinates; piecewise-linear values inside convex hull only.',
        leave_coordinate_out_supported=len(errors),leave_coordinate_out_total=len(v),
        supported_fraction=len(errors)/len(v),supported_mae_usd_per_1000=float(np.mean(errors)) if errors else None,
        records=records,observations_added=False,
        scope='Descriptive interpolation of sample means, not an identified physical law or a deployable future-cost predictor. Unsupported held-out coordinates remain missing; error is conditional on support.')
