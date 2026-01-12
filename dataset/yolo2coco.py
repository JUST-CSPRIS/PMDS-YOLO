import os
import cv2
import json
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import argparse

# Define classes
classes = ['holothurian', 'echinus', 'scallop', 'starfish', 'fish', 'corals', 'diver', 'cuttlefish', 'turtle', 'jellyfish']

parser = argparse.ArgumentParser()
parser.add_argument('--image_path', default='/home/xie/xcl/paper/code/yolov8new/ultralytics/RUOD/images', type=str, help="path of images")
parser.add_argument('--label_path', default='/home/xie/xcl/paper/code/yolov8new/ultralytics/RUOD/labels', type=str, help="path of labels .txt")
parser.add_argument('--save_path', default='/home/xie/xcl/paper/code/yolov8new/ultralytics/RUOD/data.json', type=str, help="path to save the JSON file")
arg = parser.parse_args()

def yolo2coco(arg):
    print("Loading data from ", arg.image_path, arg.label_path)

    assert os.path.exists(arg.image_path)
    assert os.path.exists(arg.label_path)

    # Define subfolders
    # image_subfolders = ['train', 'val']
    # label_subfolders = ['train', 'val']
    image_subfolders = ['train', 'val']
    label_subfolders = ['train', 'val']
    dataset = {'categories': [], 'annotations': [], 'images': []}

    # Add category information
    for i, cls in enumerate(classes, 0):
        dataset['categories'].append({'id': i, 'name': cls, 'supercategory': 'mark'})

    # Initialize annotation ID counter
    ann_id_cnt = 0

    # Process each subfolder
    for image_subfolder, label_subfolder in zip(image_subfolders, label_subfolders):
        origin_images_dir = os.path.join(arg.image_path, image_subfolder)
        origin_labels_dir = os.path.join(arg.label_path, label_subfolder)

        # Get all image files in the subfolder
        image_files = [f for f in os.listdir(origin_images_dir) if f.endswith('.jpg') or f.endswith('.png')]

        for k, image_file in enumerate(tqdm(image_files)):
            # Get the stem of the image file
            stem = image_file[:image_file.rfind(".")]
            txt_file = f'{stem}.txt'

            # Read image to get width and height
            try:
                im = cv2.imread(os.path.join(origin_images_dir, image_file))
                height, width, _ = im.shape
            except Exception as e:
                print(f'{os.path.join(origin_images_dir, image_file)} read error.\nerror:{e}')
                continue

            # Add image information
            dataset['images'].append({
                'file_name': image_file,
                'id': stem,
                'width': width,
                'height': height
            })

            # Skip if label file does not exist
            if not os.path.exists(os.path.join(origin_labels_dir, txt_file)):
                continue

            # Read label file
            with open(os.path.join(origin_labels_dir, txt_file), 'r') as fr:
                label_list = fr.readlines()
                for label in label_list:
                    label = label.strip().split()
                    x = float(label[1])
                    y = float(label[2])
                    w = float(label[3])
                    h = float(label[4])

                    # Convert to absolute coordinates
                    H, W, _ = im.shape
                    x1 = (x - w / 2) * W
                    y1 = (y - h / 2) * H
                    x2 = (x + w / 2) * W
                    y2 = (y + h / 2) * H

                    # Calculate width and height
                    width = max(0, x2 - x1)
                    height = max(0, y2 - y1)

                    # Add annotation information
                    dataset['annotations'].append({
                        'area': width * height,
                        'bbox': [x1, y1, width, height],
                        'category_id': int(label[0]),
                        'id': ann_id_cnt,
                        'image_id': stem,
                        'iscrowd': 0,
                        'segmentation': [[x1, y1, x2, y1, x2, y2, x1, y2]]
                    })
                    ann_id_cnt += 1

    # Save the result to a JSON file
    with open(arg.save_path, 'w') as f:
        json.dump(dataset, f)
        print('Save annotation to {}'.format(arg.save_path))

if __name__ == "__main__":
    yolo2coco(arg)