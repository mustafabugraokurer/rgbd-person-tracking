"""TensorRT engine building and inference (no ultralytics dependency).

TensorRT >= 11 is strongly typed (the FP16 builder flag was removed), so the ONNX graph is first
converted to FP16 (``onnxconverter-common``, FP32 I/O kept) and parsed as a strongly-typed
network. TensorRT 10.x (JetPack 6) uses the classic ``BuilderFlag.FP16`` path instead.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .detector import Detections, OnnxPersonDetector


def onnx_to_fp16(src: str | Path, dst: str | Path) -> Path:
    import onnx
    from onnxconverter_common import float16

    model = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
    onnx.save(model, str(dst))
    return Path(dst)


def build_engine(onnx_path: str | Path, engine_path: str | Path, fp16: bool = True,
                 workspace_gb: float = 1.0) -> Path:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    major = int(trt.__version__.split(".")[0])
    builder = trt.Builder(logger)
    src = Path(onnx_path)
    if major >= 11:
        if fp16:
            src = onnx_to_fp16(src, src.with_name(src.stem + "_fp16.onnx"))
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    else:
        network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(src)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed: {errs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if fp16 and major < 11:
        config.set_flag(trt.BuilderFlag.FP16)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("engine build failed")
    Path(engine_path).write_bytes(bytes(blob))
    return Path(engine_path)


class TensorRTPersonDetector(OnnxPersonDetector):
    """Runs a serialized TensorRT engine; I/O buffers are torch CUDA tensors.

    Pre/post-processing is inherited from ``OnnxPersonDetector`` so all backends share the same
    decode + NMS code path.
    """

    def __init__(self, engine_path: str | Path, conf: float = 0.4, iou: float = 0.5) -> None:
        import tensorrt as trt
        import torch

        self.torch = torch
        self.conf, self.iou = conf, iou
        self.provider = f"TensorRT {trt.__version__}"
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.buffers: dict[str, torch.Tensor] = {}
        dt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            buf = torch.empty(shape, dtype=dt[self.engine.get_tensor_dtype(name)], device="cuda")
            self.buffers[name] = buf
            self.context.set_tensor_address(name, buf.data_ptr())
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
                self.input_hw = (int(shape[2]), int(shape[3]))
            else:
                self.output_name = name

    def infer(self, x: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.cuda.stream(self.stream):
            self.buffers[self.input_name].copy_(torch.from_numpy(x), non_blocking=False)
            self.context.execute_async_v3(self.stream.cuda_stream)
            out = self.buffers[self.output_name].float().cpu().numpy()
        self.stream.synchronize()
        return out

    def detect(self, bgr: np.ndarray) -> Detections:
        x, r, pad = self.preprocess(bgr)
        return self.postprocess(self.infer(x), r, pad, bgr.shape[:2])
