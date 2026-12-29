"""Encode official validation images without opening validation labels."""
from sota_features import Encoder, DATA, MD5_128, sha, np
for ds,domain in (("bloodmnist","dinobloom"),("pathmnist","phikon")):
    path=DATA/f"{ds}_128.npz"
    assert sha(path,"md5")==MD5_128[ds]
    with np.load(path) as f:
        images=f["val_images"]
    for name in ("dinov2",domain):
        target=DATA/"sota_features"/f"{ds}_val_{name}.npz"
        if target.exists():
            continue
        encoder=Encoder(name,224,24 if name=="phikon" else 32,6,"auto")
        print(ds, name, encoder.session.get_providers(),flush=True)
        feat=encoder.encode(images,"val")
        np.savez(target,**feat,sha256=encoder.model_hash)
        del encoder,feat
    del images
