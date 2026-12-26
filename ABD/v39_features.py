"""Single-scan measurements; no fitted population state or labels."""
import numpy as np
import hashlib
from v36_features import fc_pearson, fc_windows, feature_quality, EDGES, mild_temporal_view, random_scan_features

def temporal_features(x):
    a=np.asarray(x,dtype=np.float64); n,r,t=a.shape
    # ROI-preserving summaries rather than 4005*lags direct concatenation.
    linear=[]
    for k in (1,2,4):
        c=(a[:,:,:-k]@a[:,:,k:].transpose(0,2,1))/(t-k)
        sym=(c+c.transpose(0,2,1))/2; anti=(c-c.transpose(0,2,1))/2
        linear.extend([np.diagonal(c,axis1=1,axis2=2),sym.mean(-1),anti.mean(-1),np.sqrt((anti**2).mean(-1))])
    ps=np.abs(np.fft.rfft(a,axis=-1))**2
    for lo,hi in ((1,5),(5,11),(11,21),(21,71)):
        linear.append(ps[:,:,lo:hi].sum(-1)/(ps[:,:,1:].sum(-1)+1e-9))
    d=np.diff(a,axis=-1); left=a[:,:,:-1];right=a[:,:,1:]
    higher=[(d**3).mean(-1), (d**4).mean(-1)/(d.var(-1)**2+1e-6),
            (left**2*right-left*right**2).mean(-1), (left**2*right**2).mean(-1)]
    return np.concatenate(linear,axis=1).astype('float32'),np.concatenate(higher,axis=1).astype('float32')

def phase_surrogate(a,seed):
    # Common phase at each frequency across all ROI. DC and Nyquist untouched.
    a=np.asarray(a); f=np.fft.rfft(a,axis=-1)
    ph=np.stack([np.random.default_rng(int.from_bytes(hashlib.sha256(np.ascontiguousarray(scan,dtype="<f4").tobytes()+str(seed).encode()).digest()[:8],"little")).uniform(-np.pi,np.pi,size=(1,f.shape[-1])) for scan in a]); ph[...,0]=0
    if a.shape[-1]%2==0:ph[...,-1]=0
    return np.fft.irfft(f*np.exp(1j*ph),n=a.shape[-1],axis=-1).astype('float32')

def measure(x,seed=3901,reps=8,controls=5):
    x=np.asarray(x,dtype='float32');f=fc_pearson(x);win=fc_windows(x,starts=(0,35,70),width=70)
    v=np.zeros_like(f)
    # Prespecified mixed blocks: proxy for relative uncertainty, not calibrated error variance.
    for i,a in enumerate(x):
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(np.ascontiguousarray(a,dtype="<f4").tobytes()+str(seed).encode()).digest()[:8],"little"))
        draw=[]
        for j in range(reps):
            b=(10,20,35)[j%3]; st=rng.integers(0,140,size=int(np.ceil(140/b)))
            ii=((st[:,None]+np.arange(b))%140).ravel()[:140]
            draw.append(fc_pearson(a[:,ii][None])[0])
        v[i]=np.var(draw,axis=0,ddof=1)
    l,h=temporal_features(x); views=[temporal_features(mild_temporal_view(x,k))[0] for k in range(3)]
    out=dict(fc=f,windows=win,var=v,q=np.nan_to_num(feature_quality(x)),lin=l,high=h,auxviews=np.stack(views,axis=1))
    # Matched feature families, multiple independently seeded surrogate controls.
    audit=[]
    for k in range(controls):
        perm=np.random.default_rng(seed+100+k).permutation(140); xp=x[:,:,perm]
        ph=phase_surrogate(x,seed+200+k)
        p_l,p_h=temporal_features(xp);s_l,s_h=temporal_features(ph)
        out[f'lin_perm{k}']=p_l;out[f'high_perm{k}']=p_h
        out[f'lin_phase{k}']=s_l;out[f'high_phase{k}']=s_h
        fp=fc_pearson(xp);fs=fc_pearson(ph)
        aa=np.fft.rfft(x[:min(4,len(x))],axis=-1);bb=np.fft.rfft(ph[:min(4,len(x))],axis=-1)
        # Compare all pairwise cross spectra for sampled scans.
        cross=lambda z:z[:,:,None,:]*z[:,None,:,:].conj()
        er=float(np.max(np.abs(cross(aa)-cross(bb)))/max(1.,np.max(np.abs(cross(aa)))))
        record=dict(control=k,permutation_fc=float(abs(fp-f).max()),phase_fc=float(abs(fs-f).max()),phase_cross_spectrum_rel=er)
        assert record['permutation_fc']<3e-4 and record['phase_fc']<3e-4 and er<1e-5,record
        audit.append(record)
    for k,a in out.items():assert np.isfinite(a).all(),k
    return out,audit
