"""Checks published release files: their inputs/outputs, and their embeddings against reference
files on public COCO images and prompts (the app's preprocessing)."""
import sys
import onnx
from compare import main as compare

for path in sys.argv[1:3]:
    m = onnx.load(path, load_external_data=False)
    def shape(v):
        return [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]
    print(path, "opset", [o.version for o in m.opset_import],
          "inputs", [(i.name, i.type.tensor_type.elem_type, shape(i)) for i in m.graph.input],
          "outputs", [(o.name, shape(o)) for o in m.graph.output])
# fp32 slots get the reference again: only ours-vs-reference matters here.
compare(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[3], sys.argv[4])
