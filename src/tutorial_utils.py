import argparse
import numpy as np
from tqdm import tqdm
import logging
import datetime
import open3d as o3d
from pathlib import Path
import importlib
import torch
import matplotlib.pyplot as plt
import copy

# Returns a 2D rendered viewpoint of a point cloud (pcd)
def pcd2img(pcd):
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible = False) 
    vis.add_geometry(pcd)
    vis.poll_events()
    vis.update_renderer()
    img = vis.capture_screen_float_buffer()
    vis.destroy_window()
    return img

# Returns a 2D rendered viewpoint of 2 point clouds aligned with transformation
def pcd2img_registration(source, target, transformation):
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([0, 0.651, 0.929])
    target_temp.paint_uniform_color([1, 0, 0])
    source_temp.transform(transformation)
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible = False) 
    vis.add_geometry(source_temp+target_temp)
    vis.poll_events()
    vis.update_renderer()
    img = vis.capture_screen_float_buffer()
    vis.destroy_window()
    return img

def plot_pcd_numpy(pcd_np,title):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcd_np)
    img = pcd2img(pcd)
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    
def plot_pcd_pair_numpy(pcd_np1,pcd_np2,title):
    pcd1 = o3d.geometry.PointCloud()
    pcd1.points = o3d.utility.Vector3dVector(pcd_np1)
    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(pcd_np2)
    img = pcd2img_registration(pcd1,pcd2,np.identity(4))
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()

def parse_args():
    '''PARAMETERS'''
    parser = argparse.ArgumentParser('training')
    parser.add_argument('--use_cpu', action='store_true', default=False, help='use cpu mode')
    parser.add_argument('--gpu', type=str, default='0', help='specify gpu device')
    parser.add_argument('--batch_size', type=int, default=24, help='batch size in training')
    parser.add_argument('--model', default='pointnet_cls', help='model name [default: pointnet_cls]')
    parser.add_argument('--num_category', default=10, type=int, choices=[2, 10, 40],  help='training on ModelNet10/40')
    parser.add_argument('--epoch', default=10, type=int, help='number of epoch in training')
    parser.add_argument('--learning_rate', default=0.001, type=float, help='learning rate in training')
    parser.add_argument('--num_point', type=int, default=1024, help='Point Number')
    parser.add_argument('--optimizer', type=str, default='Adam', help='optimizer for training')
    parser.add_argument('--log_dir', type=str, default=None, help='experiment root')
    parser.add_argument('--decay_rate', type=float, default=1e-4, help='decay rate')
    parser.add_argument('--use_normals', action='store_true', default=False, help='use normals')
    parser.add_argument('--process_data', action='store_true', default=False, help='save data offline')
    parser.add_argument('--use_uniform_sample', action='store_true', default=False, help='use uniform sampiling')

    args, _ = parser.parse_known_args()
    return args

def inplace_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace=True

def log_string(logger,str):
    logger.info(str)
    print(str)
    
def create_log(pytorch_args):
    #CREATE DIR
    timestr = str(datetime.datetime.now().strftime('%Y-%m-%d_%H-%M'))
    exp_dir = Path('./log/')
    exp_dir.mkdir(exist_ok=True)
    exp_dir = exp_dir.joinpath('classification')
    exp_dir.mkdir(exist_ok=True)
    if pytorch_args.log_dir is None:
        exp_dir = exp_dir.joinpath(timestr)
    else:
        exp_dir = exp_dir.joinpath(pytorch_args.log_dir)
    exp_dir.mkdir(exist_ok=True)
    checkpoints_dir = exp_dir.joinpath('checkpoints/')
    checkpoints_dir.mkdir(exist_ok=True)
    log_dir = exp_dir.joinpath('logs/')
    log_dir.mkdir(exist_ok=True)
    
    # CREATE LOG
    logger = logging.getLogger("Model")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler('%s/%s.txt' % (log_dir, pytorch_args.model))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    log_string(logger,'PARAMETER ...')
    log_string(logger,pytorch_args)
    return logger, exp_dir, checkpoints_dir


def load_model(model_path,args):
    '''MODEL LOADING'''
    num_class = args.num_category
    model_name = 'pointnet_cls'
    model = importlib.import_module(model_name)

    classifier = model.get_model(num_class, normal_channel=args.use_normals)
    if not args.use_cpu:
        classifier = classifier.cuda()

    checkpoint = torch.load(model_path, weights_only=False) # changed
    classifier.load_state_dict(checkpoint['model_state_dict'])
    return classifier


def test(model, loader, pytorch_args, num_class=2):
    mean_correct = []
    class_acc = np.zeros((num_class, 3))
    classifier = model.eval()

    for j, (points, target) in tqdm(enumerate(loader), total=len(loader)):

        if not pytorch_args.use_cpu:
            points, target = points.cuda(), target.cuda()

        points = points.transpose(2, 1)
        pred, _ = classifier(points)
        pred_choice = pred.data.max(1)[1]

        for cat in np.unique(target.cpu()):
            classacc = pred_choice[target == cat].eq(target[target == cat].long().data).cpu().sum()
            class_acc[cat, 0] += classacc.item() / float(points[target == cat].size()[0])
            class_acc[cat, 1] += 1

        correct = pred_choice.eq(target.long().data).cpu().sum()
        mean_correct.append(correct.item() / float(points.size()[0]))

    class_acc[:, 2] = class_acc[:, 0] / class_acc[:, 1]
    class_acc = np.mean(class_acc[:, 2])
    instance_acc = np.mean(mean_correct)

    return instance_acc, class_acc