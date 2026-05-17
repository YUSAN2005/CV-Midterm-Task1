import torch

def calculate_accuracy(outputs, labels):
    """计算当前 batch 的准确数量和总数量"""
    _, predicted = torch.max(outputs.data, 1)
    total = labels.size(0)
    correct = (predicted == labels).sum().item()
    return correct, total