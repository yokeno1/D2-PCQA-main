import numpy as np
import time
import open3d as o3d
import os
from PIL import Image
import cv2
import argparse

def background_crop(img, bg_threshold=250):
    """Crop white background from image. Uses threshold for robustness."""
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    col = np.mean(gray_img, axis=0)
    row = np.mean(gray_img, axis=1)
    
    # Find left boundary
    col_a = 0
    for i in range(len(col)):
        if col[i] < bg_threshold:
            col_a = i
            break
    
    # Find right boundary (fixed off-by-one)
    col_b = len(col)
    for i in range(1, len(col) + 1):
        if col[-i] < bg_threshold:
            col_b = len(col) - i + 1
            break
    
    # Find top boundary
    row_a = 0
    for i in range(len(row)):
        if row[i] < bg_threshold:
            row_a = i
            break
    
    # Find bottom boundary (fixed off-by-one)
    row_b = len(row)
    for i in range(1, len(row) + 1):
        if row[-i] < bg_threshold:
            row_b = len(row) - i + 1
            break
    
    # Ensure valid crop
    if row_a >= row_b or col_a >= col_b:
        return img
    
    return img[row_a:row_b, col_a:col_b, :]

def generate_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

# Camera Rotation
def camera_rotation(type, path, img_path):
    print(path)
    if type == 'ply':
        obj = o3d.io.read_point_cloud(path)
    elif type == 'mesh':
        obj = o3d.io.read_triangle_mesh(path,True)
        obj.compute_vertex_normals()

    if not os.path.exists(img_path+'/'):
        os.mkdir(img_path+'/')

    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False,width=1920,height=1920)
    vis.add_geometry(obj)
    ctrl = vis.get_view_control()
    

    interval = 5.82 # interval for 1 degree
    start = time.time()

    rotate_para = [[0, 0], [90 * interval, 0], [90 * interval, 0], [90 * interval, 0], [0, 90 * interval],
                   [0, 180 * interval]]
    
    for i in range(6):
        ctrl.rotate(rotate_para[i][0],rotate_para[i][1])
        vis.poll_events()
        vis.update_renderer()    
        img = vis.capture_screen_float_buffer(True)
        img = Image.fromarray((np.asarray(img)* 255).astype(np.uint8))
        img = cv2.cvtColor(np.asarray(img),cv2.COLOR_RGB2BGR) 
        # crop the main object out of the white background
        img = background_crop(img)
        cv2.imwrite(os.path.join(img_path,str(i)+'.png'),img)

    end = time.time()
    print("time consuming: ",end-start)
    vis.destroy_window()
    del ctrl
    del vis

def projection(type, path, img_path):
    # find all the objects 
    objs = os.walk(path)
    # print(objs)
    cnt = 0 
    for path,dir_list,file_list in objs:  
      cnt = cnt + 1
      for obj in file_list:
        if obj.endswith('.ply'):
            obj_name = os.path.splitext(obj)[0]
            # Remove _rotateX suffix if present (e.g., loot_27_rotate2 -> loot_27)
            if '_rotate' in obj_name:
                obj_name = obj_name.split('_rotate')[0]
            one_object_path = os.path.join(path, obj)
            # for textured mesh
            if type == 'mesh':
                # for tmq source
                # if obj.endswith('.obj') in path:
                camera_rotation(type, one_object_path,  generate_dir(os.path.join(img_path, obj_name + '.ply')))
                # else:
                #     continue
            # for colored point clouds
            elif type == 'ply':
                camera_rotation(type, one_object_path,  generate_dir(os.path.join(img_path, obj_name + '.ply')))


if __name__ == '__main__':
    # capture the projections of the 3d model
    parser = argparse.ArgumentParser()

    parser.add_argument('--type', type=str, default = 'ply') # the format of the 3D model
    parser.add_argument('--path', type=str, default = r'/mnt/f/xbx/data/sjtu/Distortion_ply_distorted/Distortion_ply_gaussian/low') #path to the file that contain .ply models
    parser.add_argument('--img_path', type=str, default = r'/mnt/f/xbx/data/sjtu/img_6_gaussian_low') # path to the generated 2D input

    config = parser.parse_args()
    projection(config.type, config.path,config.img_path)