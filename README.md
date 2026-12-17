# Smart Gallery models

ONNX files for Smart Gallery's on-device Smart search: the image and text encoders of CLIP
ViT-B/32 trained by LAION on LAION-2B with OpenCLIP (`laion2b_s34b_b79k`), quantized to int8. The app downloads them from this repository's releases when Smart
search is turned on; nothing is sent anywhere.

| File | Input | Output |
| --- | --- | --- |
| `clip_image_encoder_quant.onnx` | `input` float32 [batch, 3, 224, 224], CLIP-normalised RGB | `output` float32 [batch, 512] |
| `clip_text_encoder_quant.onnx` | `input` int64 [batch, 77], CLIP BPE ids padded with 0 | `output` float32 [batch, 512] |

Outputs are not L2-normalised. The SHA-256 of each file is in the release's `SHA256SUMS`.

## How they are made

`export.py` loads CLIP ViT-B/32 with the `laion2b_s34b_b79k` weights through
[OpenCLIP](https://github.com/mlfoundations/open_clip), exports both towers with ONNX opset 17 and
quantizes the matrix weights (and the text token embedding) with ONNX Runtime's dynamic int8
quantization (`QuantType.QInt8`).
`compare.py` checks the results against the unquantized export and reference files on a few public
COCO images. Both run in the **Export CLIP models** GitHub Actions workflow, which also publishes the
release, so every file can be traced to the script that made it.

## Licence

The model weights are LAION's CLIP ViT-B/32 laion2B-s34B-b79K, released under the MIT License
(see its [model card](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K)); the CLIP
architecture and its BPE tokenizer come from OpenAI's CLIP (MIT, Copyright (c) 2021 OpenAI). See
`LICENSE`. The scripts in this repository are under the MIT License too.
