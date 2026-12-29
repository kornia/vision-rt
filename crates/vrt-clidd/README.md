# vrt-clidd

[CLIDD](https://github.com/HITCSC/CLIDD) keypoints and descriptors on TensorRT: one engine from
image to top-K pixels, scores and L2-normed descriptors, for one image or a stereo pair.

```bash
# needs torch, kornia >= 0.10 and onnx; --ref also writes PyTorch's answer for the test
python3 crates/vrt-clidd/scripts/export_clidd.py --variant N64 --size 640x384 --batch 2 \
    --out clidd.onnx --ref ref

# on the device that will run it; no --fp16: the export already says where fp16 is safe
trtexec --onnx=clidd.onnx --saveEngine=clidd.engine

CLIDD_ENGINE=$PWD/clidd.engine CLIDD_REF=$PWD/ref \
    cargo test -p vrt-clidd --release --test gpu -- --ignored --nocapture
```

Run the test on every new TensorRT version. TensorRT 11.4.1 builds a plain GridSample export of
this model without an error, finds the right corners and returns wrong descriptors. The export
here writes the sampling out with gathers instead.

Matching is left to the caller. The authors use a dual softmax (temperature 20, least score 0.01).
Input is stretched to the engine's size, so export close to the camera's aspect ratio.

The weights are the CLIDD authors', MIT licensed.
