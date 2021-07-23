from insight_face.modules.detection.retinaface.model_class import RetinaFace
from core import support
import torch
from torch2trt import torch2trt
from torch2trt import TRTModule
import time
from insight_face.modules.recognition.insightface.insightface import InsightFaceEmbedder
from insight_face.modules.attributes.yolov5 import FaceAttributes
if __name__ == "__main__":
    sdk_config = support.get_config_yaml("configs/sdk_config.yaml")

    # model = RetinaFace(sdk_config["detector"]).model    
    # x = torch.zeros((1, 3, 224, 224)).cuda().half()
    # model_trt = torch2trt(model, [x], fp16_mode=True, max_batch_size=16)
    # torch.save(model_trt.state_dict(), 'weights/mnet1_trt.pt')

    # embedder = InsightFaceEmbedder(sdk_config["embedder"]).embedder
    # x = torch.zeros((1, 3, 112, 112)).cuda().half()
    # embedder_trt = torch2trt(embedder, [x], fp16_mode=True, max_batch_size=16)
    # torch.save(embedder_trt.state_dict(), 'weights/iresnet34_trt.pt')

    attributes = FaceAttributes(sdk_config["attributes"]).model
    x = torch.zeros((1, 3, 224, 224)).cuda()
    y = attributes(x)
    print(y[0])
    model_trt = torch2trt(attributes, [x])
    y_trt = model_trt(x)[0]


    

    # x = torch.zeros((1, 3, 224, 224)).cuda().half()
    # model = RetinaFace(sdk_config["detector"]).model
    # model_trt = TRTModule()
    # model_trt.load_state_dict(torch.load('weights/mnet1_trt.pt'))
    # with torch.no_grad():
    #     y = model(x)
    #     y_trt = model_trt(x)

    # diff = torch.abs(torch.sub(y[0], y_trt[0]))
    # print(torch.sum(diff))

    # preTime = time.time()
    # for i in range(100):
    #     with torch.no_grad():
    #         y = model(x)
    # print("Torch time:", (time.time() - preTime)/100)
    # preTime = time.time()
    # for i in range(100):
    #     with torch.no_grad():
    #        y_trt = model_trt(x)
    # print("Tensorrt time:", (time.time() - preTime)/100)
    # print(y[0])

    # del model
    # del model_trt

    # x = torch.zeros((1, 3, 112, 112)).cuda().half()
    # embedder = InsightFaceEmbedder(sdk_config["embedder"]).embedder
    # embedder_trt = TRTModule()
    # embedder_trt.load_state_dict(torch.load('weights/iresnet34_trt.pt'))
    # with torch.no_grad():
    #     y = embedder(x)
    #     y_trt = embedder_trt(x)

    # diff = torch.abs(torch.sub(y[0], y_trt[0]))
    # print(torch.sum(diff))

    # preTime = time.time()
    # for i in range(100):
    #     with torch.no_grad():
    #         y = embedder(x)
    # print("Torch time:", (time.time() - preTime)/100)
    # preTime = time.time()
    # for i in range(100):
    #     with torch.no_grad():
    #         y_trt = embedder_trt(x)
    # print("Tensorrt time:", (time.time() - preTime)/100)
    # print(y[0])