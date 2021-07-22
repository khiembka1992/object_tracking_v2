from typing import List
import numpy as np
import torch
from torchvision import transforms

from .nets import iresnet

from ..base_embedder import BaseFaceEmbedder

from ....utils.load_utils import get_file_from_url
from torch2trt import TRTModule

model_trt_urls = {
    "iresnet34": "https://bitbucket.org/khiembka1992/data/raw/e9fa4afb2bec8e00b2b9ede9cf0b9eb80d31d63d/InsightFace/iresnet34_trt.pt",
    "iresnet50": "https://bitbucket.org/khiembka1992/data/raw/e9fa4afb2bec8e00b2b9ede9cf0b9eb80d31d63d/InsightFace/iresnet34_trt.pt",
    "iresnet100": "https://bitbucket.org/khiembka1992/data/raw/e9fa4afb2bec8e00b2b9ede9cf0b9eb80d31d63d/InsightFace/iresnet34_trt.pt",
}

class InsightFaceEmbedder(BaseFaceEmbedder):

    """Implements inference of face recognition nets from InsightFace project."""

    def __init__(self, config: dict):

        self.device = config["device"]
        architecture = config["architecture"]

        if config["tensorrt"]:
            print("InsightFaceEmbedder TensorRT")
            url = model_trt_urls[architecture]
            model_trt_path = get_file_from_url(url, unzip=False)
            self.embedder = TRTModule()
            self.embedder.load_state_dict(torch.load(model_trt_path))
        else:
            if architecture == "iresnet34":
                self.embedder = iresnet.iresnet34(pretrained=True)
            elif architecture == "iresnet50":
                self.embedder = iresnet.iresnet50(pretrained=True)
            elif architecture == "iresnet100":
                self.embedder = iresnet.iresnet100(pretrained=True)
            else:
                raise ValueError(f"Unsupported network architecture: {architecture}")

            self.embedder.eval()
            self.embedder.to(self.device)
            self.embedder.half()

        mean = [0.5] * 3
        std = [0.5 * 256 / 255] * 3

        self.preprocess = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    def _preprocess(self, face: np.ndarray) -> np.ndarray:
        face_tensor = self.preprocess(face).unsqueeze(0).to(self.device).half()
        return face_tensor

    def _predict_raw(self, face: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            features = self.embedder(face)
        return features

    def _postprocess(self, raw_prediction: np.ndarray) -> np.ndarray:
        descriptor = raw_prediction[0].cpu().numpy()
        descriptor = descriptor / np.linalg.norm(descriptor)
        return descriptor

    def _get_raw_model(self):
        return self.embedder

    #Batch run
    def _preprocess_batch(self, faces: List[np.ndarray]) -> List[torch.Tensor]:
        face_tensors = []
        for face in faces:
            face_tensors.append(self.preprocess(face))
        return face_tensors

    def _predict_raw_batch(self, faces: List[torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            faces = torch.stack(faces).to(self.device).half()
            features = self.embedder(faces)
        return features.float()

    def _postprocess_batch(self, raw_predictions: torch.Tensor) -> np.ndarray:
        raw_predictions = raw_predictions.cpu().numpy()
        descriptors = raw_predictions / np.linalg.norm(raw_predictions, axis=1)[:,None]
        return descriptors
    
    def run_batch(self, images: List[np.ndarray]) -> List[np.ndarray]:
        return self._postprocess_batch(self._predict_raw_batch(self._preprocess_batch(images)))