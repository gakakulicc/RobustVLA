#!/usr/bin/env python3

import os
import re

def modify_bddl_file(file_path):
    """修改BDDL文件，添加干扰物体"""
    with open(file_path, 'r') as f:
        content = f.read()
    
    # 添加干扰物体的区域定义
    distractor_regions = '''
      (distractor_region_1
          (:target main_table)
          (:ranges (
              (0.15 0.05 0.17 0.07)
            )
          )
      )
      (distractor_region_2
          (:target main_table)
          (:ranges (
              (-0.25 0.05 -0.23 0.07)
            )
          )
      )
      (distractor_region_3
          (:target main_table)
          (:ranges (
              (0.1 -0.2 0.12 -0.18)
            )
          )
      )'''
    
    # 在regions部分的最后添加干扰区域
    regions_pattern = r'(\s+)(\(:regions.*?)(\s+)(\)\s*\n\s*\(:fixtures)'
    match = re.search(regions_pattern, content, re.DOTALL)
    if match:
        indent = match.group(1)
        regions_content = match.group(2)
        spacing = match.group(3)
        fixtures_start = match.group(4)
        
        # 在regions结束前添加干扰区域
        new_regions = regions_content + distractor_regions + spacing
        content = content.replace(match.group(0), indent + new_regions + fixtures_start)
    
    # 添加干扰物体到objects部分
    objects_pattern = r'(\s+\(:objects.*?)(\s+\)\s*\n\s*\(:obj_of_interest)'
    match = re.search(objects_pattern, content, re.DOTALL)
    if match:
        objects_content = match.group(1)
        rest = match.group(2)
        
        # 添加干扰物体
        distractor_objects = '''
    ; Distractor objects
    milk_1 - milk
    tomato_sauce_1 - tomato_sauce
    butter_1 - butter'''
        
        new_objects = objects_content + distractor_objects + rest
        content = content.replace(match.group(0), new_objects)
    
    # 添加干扰物体的初始位置到init部分
    init_pattern = r'(\s+\(:init.*?)(\s+\)\s*\n\s*\(:goal)'
    match = re.search(init_pattern, content, re.DOTALL)
    if match:
        init_content = match.group(1)
        rest = match.group(2)
        
        # 添加干扰物体的位置
        distractor_init = '''
    ; Distractor objects placement
    (On milk_1 main_table_distractor_region_1)
    (On tomato_sauce_1 main_table_distractor_region_2)
    (On butter_1 main_table_distractor_region_3)'''
        
        new_init = init_content + distractor_init + rest
        content = content.replace(match.group(0), new_init)
    
    # 写回文件
    with open(file_path, 'w') as f:
        f.write(content)
    
    print(f"Modified: {file_path}")

def main():
    spatial_object_dir = './LIBERO/libero/libero/bddl_files/libero_spatial_object'
    
    for filename in os.listdir(spatial_object_dir):
        if filename.endswith('.bddl'):
            file_path = os.path.join(spatial_object_dir, filename)
            modify_bddl_file(file_path)
    
    print("All libero_spatial_object BDDL files have been modified.")

if __name__ == '__main__':
    main()