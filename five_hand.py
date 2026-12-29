"""Traditional pattern recognition baselines, with independent per-draw standardization."""
from five_protocol import *
import subprocess
from threadpoolctl import threadpool_limits

def encode(one):
    from skimage.feature import hog,local_binary_pattern,graycomatrix,graycoprops
    # Average adjacent pixels, then use luminance for texture.
    y=one.reshape(64,2,64,2,3).mean((1,3))@np.array([.299,.587,.114])
    y=np.rint(y).astype('uint8')
    h=hog(y,orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),block_norm='L2-Hys')
    lbs=[]
    for r in (1,2):
        v=local_binary_pattern(y,8*r,r,method='uniform').astype('int32')
        for block in [v,v[:32,:32],v[32:,:32],v[:32,32:],v[32:,32:]]:
            lbs.extend(np.bincount(block.ravel(),minlength=8*r+2)/block.size)
    matrix=graycomatrix(y//16,[1,2,4],[0,np.pi/4,np.pi/2,3*np.pi/4],levels=16,symmetric=True,normed=True)
    g=np.hstack([graycoprops(matrix,k).ravel() for k in ('contrast','dissimilarity','homogeneity','ASM','energy','correlation')])
    return np.hstack((h,lbs,g)).astype(np.float32)

def chunk(ds,i,n):
    images=[np.load(WORK/(ds+'_'+s+'.npy'),mmap_mode='r') for s in ('train','test')]
    a,b=images
    ans=np.stack([encode(a[j] if j<len(a) else b[j-len(a)]) for j in range(i,len(a)+len(b),n)])
    np.save(WORK/f'{ds}_tex{i}.npy',ans)

def run(ds):
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    n=5
    workers=[subprocess.Popen([sys.executable,'-X','utf8',__file__,ds,str(i),str(n)]) for i in range(n)]
    assert all(p.wait()==0 for p in workers)
    m=len(np.load(WORK/(ds+'_train.npy'),mmap_mode='r'))
    arr=np.zeros((m+len(np.load(WORK/(ds+'_test.npy'),mmap_mode='r')),1976),np.float32)
    for i in range(n):arr[i::n]=np.load(WORK/f'{ds}_tex{i}.npy')
    assert np.isfinite(arr).all()
    print(ds,'features',arr.shape,flush=True)
    np.save(WORK/(ds+'_textures.npy'),arr)
    fits=[]
    for method,sl in zip(HAND,[slice(0,1764),slice(1764,1904),slice(1904,None),slice(None)],strict=True):
        pred=[]
        with threadpool_limits(limits=1):
            for r in episodes(ds):
                x,y=arr[r['local'],sl],np.array(r['labels'])
                scale=StandardScaler().fit(x)
                a=scale.transform(x).astype('float64')
                q=scale.transform(arr[m:,sl]).astype('float64')
                clf=SVC(kernel='rbf',C=10,gamma='scale').fit(a,y)
                pred.append(clf.predict(q))
                fits.append(dict(method=method,seed=r['seed'],shot=r['shot'],train_acc=100*clf.score(a,y)))
        np.savez_compressed(bundle(ds,method),pred=np.array(pred,np.uint8))
        print(ds,method,'done',flush=True)
    save(OUT/(ds+'_hand_training.csv'),fits)

if __name__=='__main__':
    if len(sys.argv)>1:chunk(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
    else:
        for ds in (B,P):run(ds)
