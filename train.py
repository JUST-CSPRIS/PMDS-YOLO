import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO



if __name__ == '__main__':
        for yaml_name in["yolo11","yolo11-C3k2-Faster-EMA-ASF-LSCD"]:
            model = YOLO(f'/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/models/test/{yaml_name}.yaml')
            #model.load('yolo11n.pt') # loading pretrain weights

            model.train(data='/home/xie/wns/paper/code/yolov7-coupling-evc/data/voc2012.yaml',
                        cache=False,
                        imgsz=640,
                        epochs=300,
                        batch=36,
                        close_mosaic=0,
                        workers=4, # Windows下出现莫名其妙卡主的情况可以尝试把workers设置为0
                        device='0',
                        optimizer='SGD', # using SGD
                        cos_lr=True,
                        # patience=0, # set 0 to close earlystop.
                        # resume=True, # 断点续训,YOLO初始化时选择last.pt
                        # amp=False, # close amp
                        # fraction=0.2,
                        project='runs/yolov11-improvehead/voc20120220',
                        name=yaml_name,
                        )

