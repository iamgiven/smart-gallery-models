# Smart Gallery models

ONNX files that Smart Gallery downloads when a feature that needs them is first used. Everything runs
on the phone; no photo is sent anywhere.

- [Smart search](#smart-search): release `1.0.0`
- [Photo editing](#photo-editing) (Erase and Cutout): release `editing-1.0.0`

## Smart search

ONNX files for Smart Gallery's on-device Smart search: the image and text encoders of CLIP
ViT-B/32 trained by LAION on LAION-2B with OpenCLIP (`laion2b_s34b_b79k`), quantized to int8. The app downloads them from this repository's releases when Smart
search is turned on; nothing is sent anywhere.

| File | Input | Output |
| --- | --- | --- |
| `clip_image_encoder_quant.onnx` | `input` float32 [batch, 3, 224, 224], CLIP-normalised RGB | `output` float32 [batch, 512] |
| `clip_text_encoder_quant.onnx` | `input` int64 [batch, 77], CLIP BPE ids padded with 0 | `output` float32 [batch, 512] |

Outputs are not L2-normalised. The SHA-256 of each file is in the release's `SHA256SUMS`.

### How they are made

`export.py` loads CLIP ViT-B/32 with the `laion2b_s34b_b79k` weights through
[OpenCLIP](https://github.com/mlfoundations/open_clip), exports both towers with ONNX opset 17 and
quantizes the matrix weights (and the text token embedding) with ONNX Runtime's dynamic int8
quantization (`QuantType.QInt8`).
`compare.py` checks the results against the unquantized export and reference files on a few public
COCO images. Both run in the **Export CLIP models** GitHub Actions workflow, which also publishes the
release, so every file can be traced to the script that made it.

### Licence

The model weights are LAION's CLIP ViT-B/32 laion2B-s34B-b79K, released under the MIT License
(see its [model card](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K)); the CLIP
architecture and its BPE tokenizer come from OpenAI's CLIP (MIT, Copyright (c) 2021 OpenAI). See
`LICENSE`. The scripts in this repository are under the MIT License too.

## Photo editing

These files are other people's work, republished here unchanged (only renamed) so the app always gets
the same bytes. The SHA-256 of each is in the release's `SHA256SUMS`.

| File | Used for | Made from | Licence |
| --- | --- | --- | --- |
| `lama_int4_int8.onnx` | Erase: fills in what was behind | [LaMa](https://github.com/advimman/lama) (big-lama); ONNX export by [Carve](https://huggingface.co/Carve/LaMa-ONNX), weights stored as int4/int8 by [othytenk](https://huggingface.co/othytenk/lama-int4-int8) | Apache-2.0 |
| `mobile_sam_encoder.onnx`, `mobile_sam_decoder.onnx` | Erase: finds the object inside a circle | [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) and the mask decoder of [Segment Anything](https://github.com/facebookresearch/segment-anything) (Meta); ONNX export by [vietanhdev](https://huggingface.co/vietanhdev/segment-anything-onnx-models) | Apache-2.0 (exporter: MIT) |
| `birefnet_lite_mobile.onnx` | Cutout: finds the subject | [BiRefNet_lite](https://github.com/ZhengPeng7/BiRefNet); mobile ONNX export by [sohak-gg](https://huggingface.co/sohak-gg/clearcut-birefnet-lite-mobile) | MIT |

The licence texts are in [`licenses`](licenses). The `LICENSE` file at the top covers the Smart search
models and this repository's scripts only.
