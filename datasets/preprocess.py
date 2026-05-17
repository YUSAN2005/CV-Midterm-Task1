import torch
from torchvision import transforms

def get_train_transforms(image_size=224):
    """
    训练集的数据预处理与增强
    """
    return transforms.Compose([
        transforms.Resize((256, 256)),                   
        transforms.RandomCrop((image_size, image_size)), 
        transforms.RandomHorizontalFlip(p=0.5),          
        transforms.ColorJitter(brightness=0.1, contrast=0.1), 
        transforms.ToTensor(),                           
        transforms.Normalize(                            
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

def get_val_transforms(image_size=224):
    """
    验证集的数据预处理
    """
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop((image_size, image_size)), 
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])