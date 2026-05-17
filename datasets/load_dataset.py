import torch
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import datasets
from sklearn.model_selection import train_test_split
from datasets.preprocess import get_train_transforms, get_val_transforms

class DatasetWrapper(Dataset):
    """
    自定义数据集包装器。
    用于在 Subset 划分数据集后，分别为训练集和验证集应用不同的 Transform。
    """
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        image, label = self.subset[index]
        # 如果传入了 transform，则对 PIL 图像进行预处理
        if self.transform:
            image = self.transform(image)
        return image, label

    def __len__(self):
        return len(self.subset)

def get_dataloaders(data_dir='./data', batch_size=32, test_size=0.2, num_workers=0):
    """
    获取训练集和验证集的 DataLoader
    参数:
        data_dir: 数据集存放的根目录
        batch_size: 批次大小
        test_size: 验证集所占比例 (默认 0.2)
        num_workers: 数据加载线程数 (Windows 本地建议暂设为 0)
    """
    
    print(f"正在加载/下载 Oxford-IIIT Pet 数据集至 {data_dir}...")
    full_dataset = datasets.OxfordIIITPet(
        root=data_dir,
        split='trainval',      
        target_types='category',
        download=True           
    )
    
    num_classes = len(full_dataset.classes) 
    train_indices, val_indices = train_test_split(
        range(len(full_dataset)),
        test_size=test_size,
        random_state=19934 
    )

    train_subset = Subset(full_dataset, train_indices)
    val_subset = Subset(full_dataset, val_indices)

    train_dataset = DatasetWrapper(train_subset, transform=get_train_transforms())
    val_dataset = DatasetWrapper(val_subset, transform=get_val_transforms())

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,     
        num_workers=num_workers,
        pin_memory=True     
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,      
        num_workers=num_workers,
        pin_memory=True
    )

    print(f"数据集加载完成! 训练集: {len(train_dataset)} 张, 验证集: {len(val_dataset)} 张, 类别数: {num_classes}")
    
    return train_loader, val_loader, num_classes

# ==========================================
# 本地测试代码 (当直接运行此文件时执行)
# ==========================================
if __name__ == '__main__':
    # 简单的运行测试，确保不会报错
    train_loader, val_loader, num_classes = get_dataloaders(batch_size=16)
    images, labels = next(iter(train_loader))
    print(f"Images tensor shape: {images.shape}") # 预期: [16, 3, 224, 224]
    print(f"Labels tensor shape: {labels.shape}") # 预期: [16]