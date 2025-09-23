import pycuda.driver as cuda
import pycuda.autoinit  # REQUIRED to initialize CUDA context
 # Required to initialize CUDA driver
import tensorrt as trt
import numpy as np

class YoloTRTExecutor:
    def __init__(self, engine_path, batch_size=16):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.batch_size = batch_size
        self.engine = self._load_engine(engine_path)
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.input_binding_idx = self.engine.get_binding_index("images")
        self.output_binding_idx = 1  # Assuming only one output
        self.input_shape = self.engine.get_binding_shape(self.input_binding_idx)

        # Allocate device memory
        self.input_host = cuda.pagelocked_empty(
            trt.volume(self.input_shape), dtype=np.float32, order='C')
        self.input_device = cuda.mem_alloc(self.input_host.nbytes)

        self.output_shape = self.engine.get_binding_shape(self.output_binding_idx)
        self.output_host = cuda.pagelocked_empty(
            trt.volume(self.output_shape), dtype=np.float32, order='C')
        self.output_device = cuda.mem_alloc(self.output_host.nbytes)

    def _load_engine(self, engine_path):
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            return runtime.deserialize_cuda_engine(f.read())

    def infer(self, batch_images):
        # batch_images: numpy array (B, C, H, W), already preprocessed
        np.copyto(self.input_host, batch_images.ravel())

        # Async copy host → device
        cuda.memcpy_htod_async(self.input_device, self.input_host, self.stream)

        # Execute inference async
        self.context.execute_async_v2(
            bindings=[int(self.input_device), int(self.output_device)],
            stream_handle=self.stream.handle)

        # Async copy device → host
        cuda.memcpy_dtoh_async(self.output_host, self.output_device, self.stream)
        self.stream.synchronize()

        return np.array(self.output_host).reshape(self.output_shape)

import torch

class Boxes:
    def __init__(self, boxes_array):
        self.data = torch.from_numpy(boxes_array).float()  # shape: (N, 6)
        self.cls = self.data[:, 5] if self.data.shape[1] > 5 else torch.zeros((self.data.shape[0],))

class MockResult:
    def __init__(self, boxes_array):
        self.boxes = Boxes(boxes_array)

def decode_yolo_output(trt_output, batch_size, conf_thresh=0.25):
    # Assume output shape is (B * N, 6), reshape accordingly
    output = trt_output.reshape(batch_size, -1, 6)
    decoded_results = []

    for i in range(batch_size):
        frame_output = output[i]
        valid = frame_output[frame_output[:, 4] >= conf_thresh]
        decoded_results.append(MockResult(valid))

    return decoded_results

