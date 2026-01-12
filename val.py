import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import warnings
import torch
from torch.cuda import device

warnings.filterwarnings('ignore')
from ultralytics import YOLO
import os



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


if __name__ == '__main__':

    model = YOLO('/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/train/exp16yolo11.yaml/weights/best.pt') # 选择训练好的权重路径
    model.val(
        data='/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/datasets/URPC.yaml',
        split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
        imgsz=640,
        batch=1,
        device='1',
        # rect=False,
        # save_json=True, # if you need to cal coco metrice
        project='runs/val',
        name='exp',
    )

    # model = YOLO(
    #         '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/train/exp11yolo11-C3k2-Faster-EMA.yaml/weights/best.pt')  # 选择训练好的权重路径
    # model.val(
    #     data='/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/datasets/URPC.yaml',
    #     split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=640,
    #     batch=1,
    #     iou=0.6,
    #
    #     # rect=False,
    #     # save_json=True, # if you need to cal coco metrice
    #     project='runs/val',
    #     name='exp',
    # )

    # model = YOLO('/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/train/yolo11-FeaturePyramidSharedConv.yaml/weights/best.pt')  # 选择训练好的权重路径
    # model.val(
    #     data='/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/datasets/URPC.yaml',
    #     split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=640,
    #     batch=1,
    #     iou=0.6,
    #     # rect=False,
    #     # save_json=True, # if you need to cal coco metrice
    #     project='runs/val',
    #     name='exp',
    # )

    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/train/exp19yolo11-RSCD.yaml/weights/best.pt')  # 选择训练好的权重路径
    # model.val(
    #     data='/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/datasets/URPC.yaml',
    #     split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=640,
    #     batch=1,
    #     iou=0.6,
    #     # rect=False,
    #     # save_json=True, # if you need to cal coco metrice
    #     project='runs/val',
    #     name='exp',
    # )



    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/train/exp22yolo11-RSCD-FeaturePyramidShaerConv-FasterEma.yaml/weights/best.pt')  # 选择训练好的权重路径
    # model.val(
    #     data='/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/datasets/URPC.yaml',
    #     split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=640,
    #     batch=1,
    #     iou=0.6,
    #     # rect=False,
    #     # save_json=True, # if you need to cal coco metrice
    #     project='runs/val',
    #     name='exp',
    # )

    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/yolov11/yolo11-RSCD-FeaturePyramidShaerConv/weights/best.pt')  # 选择训练好的权重路径
    # model.val(
    #     data='/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/datasets/URPC.yaml',
    #     split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=640,
    #     batch=64,
    #     iou=0.6,
    #     # rect=False,
    #     # save_json=True, # if you need to cal coco metrice
    #     project='runs/val',
    #     name='exp',
    # )
    #
    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/yolov11/yolo11-RSCD-FasterEma/weights/best.pt')  # 选择训练好的权重路径
    # model.val(
    #     data='/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/datasets/URPC.yaml',
    #     split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=640,
    #     batch=64,
    #     iou=0.6,
    #     # rect=False,
    #     # save_json=True, # if you need to cal coco metrice
    #     project='runs/val',
    #     name='exp',
    # )



    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/yolov11/yolo11-C3k2-Faster-EMA-ASF(improve)/weights/best.pt')  # 选择训练好的权重路径
    # model.val(
    #     data='/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/datasets/URPC.yaml',
    #     split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=640,
    #     batch=1,
    #     # rect=False,
    #     # save_json=True, # if you need to cal coco metrice
    #     project='runs/val',
    #     name='exp',
    # )

    model = YOLO(
        '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/yolov11-improvehead/yolo11-C3k2-Faster-EMA-ASF-LSCD/weights/best.pt')  # 选择训练好的权重路径
    model.val(
        data='/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/datasets/URPC.yaml',
        split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
        imgsz=740,
        batch=1,
        iou=0.55,
        device='1',
        # rect=False,
        # save_json=True, # if you need to cal coco metrice
        project='runs/val',
        name='exp',
    )
    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/yolov11-improvehead/yolo11-ASF2/weights/best.pt')  # 选择训练好的权重路径
    # model.val(
    #     data='/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/datasets/URPC.yaml',
    #     split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=740,
    #     batch=1,
    #     # rect=False,
    #     # save_json=True, # if you need to cal coco metrice
    #     project='runs/val',
    #     name='exp',
    # )
    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/test/ruod3/weights/best.pt')  # 选择训练好的权重路径
    # model.val(
    #     data='/home/xie/xcl/paper/code/yolov8new/ultralytics/ultralytics/cfg/datasets/ruod.yaml',
    #     split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=740,
    #     batch=1,
    #     iou=0.55,
    #     # rect=False,
    #     # save_json=True, # if you need to cal coco metrice
    #     project='runs/val',
    #     name='ruod',
    # )
    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/train/exp16yolo11.yaml/weights/best.pt')  # 选择训练好的权重路径
    # model.val(
    #     data='/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/datasets/URPC.yaml',
    #     split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=640,
    #     batch=1,
    #     iou=0.7,
    #     # rect=False,
    #     save_json=True, # if you need to cal coco metrice
    #     project='runs/val/yolov11urpc',
    #     name='urpc',
    # )
    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/yolov11-improvehead/ruod0220/yolo11/weights/best.pt')  # 选择训练好的权重路径
    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/yolov11-improvehead/voc20120220/yolo11-C3k2-Faster-EMA-ASF-LSCD/weights/best.pt')
    # model.val(
    #     data='/home/xie/wns/paper/code/yolov7-coupling-evc/data/voc2012.yaml',
    #     split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=640,
    #     batch=16,
    #     iou=0.5,
    #     # rect=False,
    #     #save_json=True, # if you need to cal coco metrice
    #     project='runs/val/urpc4',
    #     name='urpc',
    # )
    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/yolov11-improvehead/ruod/yolo11-C3k2-Faster-EMA-ASF-LSCD/weights/best.pt')
    # model.val(
    #     data='/home/xie/xcl/paper/code/yolov8new/ultralytics/ultralytics/cfg/datasets/ruod.yaml',
    #     split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=640,
    #     batch=16,
    #     iou=0.55,
    #     # rect=False,
    #     save_json=True, # if you need to cal coco metrice
    #     project='runs/val/urpc4/test',
    #     name='urpc',
    # )
    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/yolov11-improvehead/ruod/yolo11/weights/best.pt')
    # model.val(
    #     data='/home/xie/xcl/paper/code/yolov8new/ultralytics/ultralytics/cfg/datasets/ruod.yaml',
    #     split='val',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=640,
    #     batch=1,
    #     iou=0.65,
    #     # rect=False,
    #     save_json=True, # if you need to cal coco metrice
    #     project='runs/val/urpc4/test',
    #     name='urpc',
    # )
    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/yolov11-improvehead/wsodd0221/yolo112/weights/best.pt')
    # model.val(
    #     data='/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/datasets/wsodd.yaml',
    #     split='test',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=640,
    #     batch=1,
    #     iou=0.7,
    #     # rect=False,
    #     save_json=True, # if you need to cal coco metrice
    #     project='runs/val/urpc4/test',
    #     name='urpc',
    # )
    # model = YOLO(
    #     '/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/runs/yolov11-improvehead/wsodd0221/yolo11-C3k2-Faster-EMA-ASF-LSCD/weights/best.pt')
    # model.val(
    #     data='/home/xie/wns/paper/code/ultralytics-yolo11-20241112/ultralytics-yolo11-main/ultralytics/cfg/datasets/wsodd.yaml',
    #     split='test',  # split可以选择train、val、test 根据自己的数据集情况来选择.
    #     imgsz=640,
    #     batch=1,
    #     iou=0.55,
    #     # rect=False,
    #     save_json=True, # if you need to cal coco metrice
    #     project='runs/val/urpc4/test',
    #     name='urpc',
    # )