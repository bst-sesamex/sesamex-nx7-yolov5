简体中文 | [English](./use.md)

# use — Directory guide

1. `model/`
   - NX-7100-D032-M BSTNNX FP16 packages, 4 packages (yolov5s/m/l/x) with 5 files each
2. `runtime/`
   - On-board deployment: `cpp/` is the CMake C++ demo, `python/` is the Python demo calling libbsnnrt via ctypes
3. `conversion/`
   - Model compilation: v7.0 pt-to-onnx (raw three heads) export script, upstream assets committed in-repo, batch compile script
4. `evaluator/`
   - Accuracy validation: MAE & cosine similarity, 100 random COCO val2017 images, dual backend
5. `benchmarks/`
   - On-board FPS results and how to reproduce them
6. `test_data/`
   - Test images
7. `tools/`
   - Package integrity check, asset check, board deploy, benchmark scripts
