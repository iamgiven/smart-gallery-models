"""
Checks the exported files: cosine similarity of their embeddings against reference files (and the
fp32 export) on a few public COCO images and some prompts, with the app's preprocessing (largest
centred square, nearest-neighbour to 224, /255, CLIP mean/std; text: CLIP BPE ids padded to 77).
"""
import io
import sys
import urllib.request

import numpy as np
import onnxruntime as ort
import open_clip
from PIL import Image

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
IMAGES = [
    "http://images.cocodataset.org/val2017/000000039769.jpg",
    "http://images.cocodataset.org/val2017/000000000139.jpg",
    "http://images.cocodataset.org/val2017/000000000285.jpg",
    "http://images.cocodataset.org/val2017/000000000632.jpg",
    "http://images.cocodataset.org/val2017/000000000724.jpg",
    "http://images.cocodataset.org/val2017/000000000776.jpg",
    "http://images.cocodataset.org/val2017/000000000785.jpg",
    "http://images.cocodataset.org/val2017/000000000802.jpg",
]
PROMPTS = [
    "a photo of a cat", "a photo of a bear", "a stop sign", "teddy bears",
    "a person skiing", "a kitchen", "a bedroom", "a living room with a tv", "a dog",
]


def prep(img):
    img = img.convert("RGB")
    img.thumbnail((225, 225))
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((224, 224), Image.NEAREST)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


def norm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def run(path, x):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return norm(s.run(None, {s.get_inputs()[0].name: x})[0])


def main(ours_img, ours_txt, ref_img, ref_txt, fp_img, fp_txt):
    imgs = []
    for u in IMAGES:
        data = urllib.request.urlopen(u, timeout=60).read()
        imgs.append(prep(Image.open(io.BytesIO(data))))
    x = np.concatenate(imgs)
    ids = open_clip.tokenize(PROMPTS).numpy().astype(np.int64)
    oi = np.concatenate([run(ours_img, x[i:i + 1]) for i in range(len(x))])
    ri = np.concatenate([run(ref_img, x[i:i + 1]) for i in range(len(x))])
    fi = np.concatenate([run(fp_img, x[i:i + 1]) for i in range(len(x))])
    ot = np.concatenate([run(ours_txt, ids[i:i + 1]) for i in range(len(ids))])
    rt = np.concatenate([run(ref_txt, ids[i:i + 1]) for i in range(len(ids))])
    ft = np.concatenate([run(fp_txt, ids[i:i + 1]) for i in range(len(ids))])
    print("image cos ours-vs-reference:", np.round((oi * ri).sum(1), 4).tolist())
    print("image cos ours-vs-fp32     :", np.round((oi * fi).sum(1), 4).tolist())
    print("image cos reference-vs-fp32:", np.round((ri * fi).sum(1), 4).tolist())
    print("text  cos ours-vs-reference:", np.round((ot * rt).sum(1), 4).tolist())
    print("text  cos ours-vs-fp32     :", np.round((ot * ft).sum(1), 4).tolist())
    for name, a, b in [("ours", oi, ot), ("reference", ri, rt), ("fp32", fi, ft)]:
        sims = a @ b.T
        print(f"{name:9s} best prompt per image:", [PROMPTS[j] for j in sims.argmax(1)])
        print(f"{name:9s} best score per image :", np.round(sims.max(1), 3).tolist())


if __name__ == "__main__":
    main(*sys.argv[1:7])
