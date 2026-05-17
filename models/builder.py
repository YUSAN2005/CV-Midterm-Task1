from models.resnet import CustomResNet
from models.vit import build_swin_transformer

def build_model(config):
    """
    根据配置字典自动实例化对应的模型
    """
    model_name = config.get("model_name", "resnet18").lower()
    num_classes = config.get("num_classes", 37)
    pretrained = config.get("pretrained", True)
    
    if "resnet" in model_name:
        attention = config.get("attention", None)
        return CustomResNet(
            model_name=model_name, 
            num_classes=num_classes, 
            pretrained=pretrained,
            attention=attention
        )
    elif "swin" in model_name or "vit" in model_name:
        return build_swin_transformer(
            num_classes=num_classes,
            pretrained=pretrained
        )
    else:
        raise ValueError(f"不支持的模型类型: {model_name}")