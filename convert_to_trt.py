from insight_face.modules.detection.retinaface.model_class import RetinaFace
from core import support
import torch
from torch2trt import torch2trt
from torch2trt import TRTModule

from insight_face.modules.recognition.insightface.insightface import InsightFaceEmbedder

if __name__ == "__main__":
    sdk_config = support.get_config_yaml("configs/sdk_config.yaml")

    model = RetinaFace(sdk_config["detector"]).model    
    x = torch.zeros((1, 3, 224, 224)).cuda().half()
    model_trt = torch2trt(model, [x])
    torch.save(model_trt.state_dict(), 'weights/mnet1_trt.pth')

    embedder = InsightFaceEmbedder(sdk_config["embedder"]).embedder
    x = torch.zeros((1, 3, 112, 112)).cuda().half()
    embedder_trt = torch2trt(embedder, [x])
    torch.save(embedder_trt.state_dict(), 'weights/iresnet34_trt.pth')