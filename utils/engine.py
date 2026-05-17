import torch
from tqdm import tqdm
from utils.metrics import calculate_accuracy

def train_one_epoch(model, train_loader, optimizer, criterion, device):
    """单轮训练逻辑"""
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    progress_bar = tqdm(train_loader, desc="Training", leave=False)
    for images, labels in progress_bar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        correct, total = calculate_accuracy(outputs, labels)
        train_correct += correct
        train_total += total
        
        progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})
        
    return train_loss / len(train_loader), 100 * train_correct / train_total

def evaluate(model, val_loader, criterion, device):
    """验证集评估逻辑"""
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Evaluating", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            correct, total = calculate_accuracy(outputs, labels)
            val_correct += correct
            val_total += total
            
    return val_loss / len(val_loader), 100 * val_correct / val_total