import torch
import torch.nn as nn
from torchvision import models
from models.attention import SEBlock

class CustomResNet(nn.Module):
    def __init__(self, model_name='resnet18', num_classes=37, pretrained=True, attention=None):
        super(CustomResNet, self).__init__()
        
        weights = "IMAGENET1K_V1" if pretrained else None
        base_model = getattr(models, model_name)(weights=weights)
        
        self.backbone = nn.Sequential(*list(base_model.children())[:-2])
        
        in_features = base_model.fc.in_features

        self.attention_module = None
        if attention == 'SE':
            self.attention_module = SEBlock(channel=in_features)
            print("已在 ResNet 末端挂载 SE-Block 注意力机制")
            
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        x = self.backbone(x)
        if self.attention_module:
            x = self.attention_module(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x