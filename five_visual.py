"""Render numerical feature maps for a training example, using the hand-designed baseline."""
from five_protocol import *
from skimage.feature import hog,graycomatrix,local_binary_pattern
from PIL import Image
from matplotlib import colormaps
ASSET=ROOT/'docs/five/assets/five'
ASSET.mkdir(parents=True,exist_ok=True)
def fig(mat,name):
    a=(mat-mat.min())/(mat.max()-mat.min()+1e-10)
    Image.fromarray(colormaps['viridis'](a,bytes=True)[:,:,:3]).save(ASSET/(name+'.png'))
def run():
    d=B
    r=episodes(d)[0]
    j=r['labels'].index(5)
    im=np.load(WORK/(d+'_train.npy'),mmap_mode='r')[r['local'][j]]
    Image.fromarray(im).save(ASSET/'original.png')
    y=np.rint(im.reshape(64,2,64,2,3).mean((1,3))@np.array([.299,.587,.114])).astype(np.uint8)
    _,v=hog(y,orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),block_norm='L2-Hys',visualize=True)
    fig(np.sqrt(np.maximum(v,0)),'hog')
    fig(local_binary_pattern(y,8,1,method='uniform'),'lbp')
    fig(np.log1p(graycomatrix(y//16,[1],[0],levels=16,symmetric=True)[:,:,0,0]),'glcm')
    dump(OUT/'map_source.json',dict(dataset=d,seed=0,train_id=r['train_ids'][j],label=5))
if __name__=='__main__':run()
