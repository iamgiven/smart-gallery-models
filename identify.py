"""Which CLIP ViT-B/32 weights do the reference files hold? Compares each candidate (fp32, torch)
with the reference ONNX files on the same images and prompts."""
import io
import sys
import urllib.request

import numpy as np
import onnxruntime as ort
import open_clip
import torch
from PIL import Image

from compare import IMAGES, PROMPTS, prep, norm


class QuickGELU(torch.nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


def acts(blocks, kind):
    for b in blocks:
        b.mlp.gelu = torch.nn.GELU() if kind == "gelu" else QuickGELU()


def main(ref_img, ref_txt):
    x = np.concatenate([prep(Image.open(io.BytesIO(urllib.request.urlopen(u, timeout=60).read()))) for u in IMAGES])
    ids = open_clip.tokenize(PROMPTS).numpy().astype(np.int64)
    si = ort.InferenceSession(ref_img, providers=["CPUExecutionProvider"])
    st = ort.InferenceSession(ref_txt, providers=["CPUExecutionProvider"])
    ri = norm(np.concatenate([si.run(None, {si.get_inputs()[0].name: x[i:i + 1]})[0] for i in range(len(x))]))
    rt = norm(np.concatenate([st.run(None, {st.get_inputs()[0].name: ids[i:i + 1]})[0] for i in range(len(ids))]))
    cands = [
        ("ViT-B-32", "openai"),
        ("ViT-B-32", "laion2b_s34b_b79k"),
        ("ViT-B-32", "laion2b_e16"),
        ("ViT-B-32-quickgelu", "laion400m_e32"),
        ("ViT-B-32", "datacomp_xl_s13b_b90k"),
        ("ViT-B-32-quickgelu", "metaclip_fullcc"),
    ]
    for arch, tag in cands:
        try:
            m, _, _ = open_clip.create_model_and_transforms(arch, pretrained=tag)
        except Exception as e:
            print(arch, tag, "failed:", e)
            continue
        m.eval()
        for ia in ("gelu", "quickgelu"):
            for ta in ("gelu", "quickgelu"):
                acts(m.visual.transformer.resblocks, ia)
                acts(m.transformer.resblocks, ta)
                with torch.no_grad():
                    ei = norm(m.encode_image(torch.from_numpy(x)).numpy())
                    et = norm(m.encode_text(torch.from_numpy(ids)).numpy())
                print(f"{arch:20s} {tag:24s} img={ia:9s} txt={ta:9s} "
                      f"cos img {np.mean((ei * ri).sum(1)):.4f}  cos txt {np.mean((et * rt).sum(1)):.4f}")
        del m


if __name__ == "__main__":
    main(*sys.argv[1:3])
