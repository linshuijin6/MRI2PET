import pandas as pd
from sklearn.model_selection import train_test_split
import nibabel as nib
import torch

def safe_load(path):
    return torch.load(path, map_location=torch.device("cuda:0"))

def get_subject_id(filename):
    """从文件名中提取统一的 subject ID（前三个部分，如 '002_S_0295'）"""
    parts = filename.split('_')
    return f"{parts[0]}_{parts[1]}_{parts[2]}"


# 自定义加载函数
def mat_load(filepath):
    """
    使用 nibabel 加载 NIfTI 文件，并转换为 NumPy 数组。
    """
    return nib.load(filepath).get_fdata()


def main():
    import logging
    logging.basicConfig(level=logging.INFO)
    import os
    import json
    import torch.nn.functional as F

    # 0.训练参数设置
    base_dir = "/mnt/nfsdata/nfsdata/linshuijin/ADNILT/ADNI1234_mri_fdg_av45_original"

    size_of_dataset = None  # 设置为 None 以使用完整数据集，或设置为所需的样本数量
    # bio_model.to(device)
    # bio_model.eval()
    # 加载优化后的描述
    # 2. 预处理数据，对患者信息生成Text Embeddings via BiomedCLIP
    mri_dir = os.path.join(base_dir, "mri_strip_registered")
    av45_dir = os.path.join(base_dir, "PET1_AV45_strip_registered")
    fdg_dir = os.path.join(base_dir, "PET2_FDG_strip_registered")
    csv_path = os.path.join(base_dir, 'filtered_subjects_with_description.csv')

    # JSON 文件保存路径（保持不变）
    train_json_path = "./train_data_with_description.json"
    val_json_path = "./val_data_with_description.json"

    # 加载 CSV 文件（保持不变）
    csv_data = pd.read_csv(csv_path)
    csv_dict = csv_data.set_index("Subject ID").to_dict(orient='index')

    # 获取文件列表（保持不变）
    mri_files = sorted(os.listdir(mri_dir))
    av45_files = sorted(os.listdir(av45_dir))
    fdg_files = sorted(os.listdir(fdg_dir))



    # 使用统一的 get_subject_id 处理所有文件（保持不变）
    mri_dict = {get_subject_id(f): os.path.join(mri_dir, f) for f in mri_files}
    av45_dict = {get_subject_id(f): os.path.join(av45_dir, f) for f in av45_files}
    fdg_dict = {get_subject_id(f): os.path.join(fdg_dir, f) for f in fdg_files}

    # 匹配文件并加入描述信息和 Subject ID
    paired_data = []
    for patient_id, mri_file in mri_dict.items():
        if patient_id in av45_dict and patient_id in fdg_dict:
            # 检查描述信息是否存在
            description = csv_dict.get(patient_id, {}).get('Description',None)  # 从 csv_dict 中获取 Description 信息
            # 构建数据条目
            paired_data.append({
                "name": patient_id,  # 添加 name 字段
                "research_group": csv_dict.get(patient_id, {}).get("Research Group", None),
                "sex": csv_dict.get(patient_id, {}).get("Sex", None),
                "weight": csv_dict.get(patient_id, {}).get("Weight", None),
                "age": csv_dict.get(patient_id, {}).get("Age", None),
                "mri": os.path.join(mri_dir, mri_file),
                "av45": os.path.join(av45_dir, av45_dict[patient_id]),
                "fdg": os.path.join(fdg_dir, fdg_dict[patient_id]),
                "mmse":csv_dict.get(patient_id, {}).get("MMSE Total Score", None),
                "gdscale":csv_dict.get(patient_id, {}).get("GDSCALE Total Score", None),
                "cdr":csv_dict.get(patient_id, {}).get("Global CDR", None),
                "faq":csv_dict.get(patient_id, {}).get("FAQ Total Score", None),
                "npiq":csv_dict.get(patient_id, {}).get("NPI-Q Total Score", None),
                "description": description  # 加入 Description 信息
            })
    if size_of_dataset:
        paired_data = paired_data[:size_of_dataset]  # 根据需要调整数据集大小
    print(f"Total matched pairs with description: {len(paired_data)}")
    # 在 paired_data 中新增键 fdg_index 和 av45_index
    for idx, data in enumerate(paired_data):
        data["fdg_index"] = idx  # 将样本在 paired_data 中的索引作为 fdg_index
        data["av45_index"] = idx


    # 划分训练集和验证集
    train_data, val_data = train_test_split(paired_data, test_size=int(len(paired_data)*0.1), random_state=42)

    print(f"Training set size: {len(train_data)}")
    print(f"Validation set size: {len(val_data)}")

    if not os.path.exists(train_json_path):
        # 保存到 JSON 文件
        with open(train_json_path, "w") as f:
            json.dump(train_data, f, indent=4)
        with open(val_json_path, "w") as f:
            json.dump(val_data, f, indent=4)
        print(f"Saved train data to: {train_json_path}")
        print(f"Saved validation data to: {val_json_path}")
    else:
        print(f"JSON files already exist. Skipping save step.")

    with open(train_json_path, "r") as f:
        train_data = json.load(f)
    print(f"Loaded {len(train_data)} training samples.")
    print("First training sample:", train_data[0])

    # 验证验证集
    with open(val_json_path, "r") as f:
        val_data = json.load(f)
    print(f"Loaded {len(val_data)} validation samples.")
    print("First validation sample:", val_data[0])



if __name__ == "__main__":
    main()