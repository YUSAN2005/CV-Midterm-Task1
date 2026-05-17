import torch.nn as nn
from torchvision import models

def build_swin_transformer(num_classes=37, pretrained=True):
    """
    构建 Swin-T (Swin Transformer Tiny)
    """
    weights = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.swin_t(weights=weights)
    
    in_features = model.head.in_features
    model.head = nn.Linear(in_features, num_classes)
    
    print(f"已加载 Swin-T 模型 | 预训练: {pretrained}")
    return model