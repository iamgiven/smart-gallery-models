"""
Exports CLIP ViT-B/32 trained by LAION on LAION-2B with OpenCLIP (laion2b_s34b_b79k, MIT) to two
ONNX files and quantizes them with ONNX Runtime's dynamic int8 quantization:

  clip_image_encoder_quant.onnx  input  "input"  float32 [batch, 3, 224, 224] (CLIP-normalised RGB)
                                 output "output" float32 [batch, 512] (not normalised)
  clip_text_encoder_quant.onnx   input  "input"  int64 [batch, 77] (CLIP BPE ids, padded with 0)
                                 output "output" float32 [batch, 512] (not normalised)

The image tower uses exact GELU (as trained) and the text tower QuickGELU (the activation layout
of the reference files these replace, which this matches); opset 17; matrix weights quantized to signed int8 (QInt8), the
text token embedding to 8 bits as well; the image patch convolution stays float.
"""
import argparse
import torch
import open_clip
from onnxruntime.quantization import QuantType, quantize_dynamic


class QuickGELU(torch.nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class Image(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.visual = model.visual

    def forward(self, x):
        return self.visual(x)


class Text(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids):
        # open_clip's encode_text, with the end-mark position found on int32 ids (ONNX Runtime has
        # no ArgMax for int64).
        m = self.model
        x = m.token_embedding(ids)
        x = x + m.positional_embedding
        x = m.transformer(x, attn_mask=m.attn_mask)
        x = m.ln_final(x)
        eot = ids.to(torch.int32).argmax(dim=-1)
        x = x[torch.arange(x.shape[0]), eot]
        proj = m.text_projection
        return proj(x) if isinstance(proj, torch.nn.Linear) else x @ proj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-act", choices=["gelu", "quickgelu"], default="quickgelu")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    try:
        torch.backends.mha.set_fastpath_enabled(False)
    except Exception:
        pass
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model.eval()
    for blk in model.visual.transformer.resblocks:
        blk.mlp.gelu = torch.nn.GELU()
    for blk in model.transformer.resblocks:
        blk.mlp.gelu = torch.nn.GELU() if a.text_act == "gelu" else QuickGELU()

    img = f"{a.out}/image_fp32.onnx"
    txt = f"{a.out}/text_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(
            Image(model), torch.randn(1, 3, 224, 224), img,
            input_names=["input"], output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            opset_version=17, do_constant_folding=True,
        )
        ids = torch.zeros(1, 77, dtype=torch.long)
        ids[0, 0] = 49406
        ids[0, 1] = 320
        ids[0, 2] = 49407
        torch.onnx.export(
            Text(model), ids, txt,
            input_names=["input"], output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            opset_version=17, do_constant_folding=True,
        )
    # Image: only the matrix multiplications (the patch convolution stays float, as ONNX Runtime has
    # no int8 ConvInteger on CPU). Text: the matrix multiplications and the token embedding.
    quantize_dynamic(img, f"{a.out}/clip_image_encoder_quant.onnx", weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul"])
    quantize_dynamic(txt, f"{a.out}/clip_text_encoder_quant.onnx", weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gather"])


if __name__ == "__main__":
    main()
