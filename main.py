import os
import argparse
import torch
import torch.nn as nn
import random
import sys
import numpy as np
from configs.baseline_config import baseline_config
from configs.vit_config import vit_config

weights_dir = os.path.join(os.getcwd(), 'weights')
os.makedirs(weights_dir, exist_ok=True)
torch.hub.set_dir(weights_dir)

from datasets.load_dataset import get_dataloaders
from models.builder import build_model
from utils.engine import train_one_epoch, evaluate
from utils.logger import init_logger, log_metrics
from utils.grid_search import run_grid_search 

def set_seed(seed=0):
    """
    锁定全局随机种子以确保实验可复现
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"已锁定全局随机种子: {seed}")

def main():
    set_seed(19934)
    parser = argparse.ArgumentParser(description="CV Midterm Task 1")
    parser.add_argument('--config', type=str, default=None, choices=['baseline', 'vit'], help='指定配置文件')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'eval', 'search'])
    parser.add_argument('--model', type=str, default='resnet34', help='resnet18, resnet34, swin_t')
    parser.add_argument('--attention', type=str, default=None)
    parser.add_argument('--pretrained', action='store_true', default=True)
    parser.add_argument('--no_pretrained', action='store_false', dest='pretrained')
    
    parser.add_argument('--lr_fc', type=float, default=1e-3, help='输出层学习率')
    parser.add_argument('--lr_backbone', type=float, default=1e-5, help='骨干层学习率')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--ckpt', type=str, default='best_model.pth')

    args = parser.parse_args()

    if args.config == 'baseline':
        print("正在从 configs/baseline_config.py 加载配置...")
        if '--model' not in sys.argv: args.model = baseline_config['model_name']
        if '--epochs' not in sys.argv: args.epochs = baseline_config['epochs']
        if '--batch_size' not in sys.argv: args.batch_size = baseline_config['batch_size']
        if '--lr_fc' not in sys.argv: args.lr_fc = baseline_config['lr_fc']
        if '--lr_backbone' not in sys.argv: args.lr_backbone = baseline_config['lr_backbone']
        if '--ckpt' not in sys.argv: args.ckpt = baseline_config['checkpoint_path']

        if '--no_pretrained' not in sys.argv and '--pretrained' not in sys.argv:
            args.pretrained = baseline_config['pretrained']
            
    elif args.config == 'vit':
        print("正在从 configs/vit_config.py 加载配置...")
        if '--model' not in sys.argv: args.model = vit_config['model_name']
        if '--epochs' not in sys.argv: args.epochs = vit_config['epochs']
        if '--batch_size' not in sys.argv: args.batch_size = vit_config['batch_size']
        if '--lr_fc' not in sys.argv: args.lr_fc = vit_config.get('lr_head', 5e-4)
        if '--lr_backbone' not in sys.argv: args.lr_backbone = vit_config['lr_backbone']
        if '--ckpt' not in sys.argv: args.ckpt = vit_config['checkpoint_path']
        if '--no_pretrained' not in sys.argv and '--pretrained' not in sys.argv:
            args.pretrained = vit_config['pretrained']

    if args.mode == 'search':
        run_grid_search(model_name=args.model)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, num_classes = get_dataloaders(batch_size=args.batch_size)

    model_config = {
        "model_name": args.model,
        "num_classes": num_classes,
        "pretrained": args.pretrained,
        "attention": args.attention
    }
    model = build_model(model_config).to(device)
    criterion = nn.CrossEntropyLoss()

    if args.mode == 'train':
        init_logger(vars(args))
        
        head_params = model.fc.parameters() if hasattr(model, 'fc') else model.head.parameters()
        backbone_params = [p for n, p in model.named_parameters() if 'fc' not in n and 'head' not in n]

        optimizer = torch.optim.Adam([
            {'params': backbone_params, 'lr': args.lr_backbone},
            {'params': head_params, 'lr': args.lr_fc}
        ])

        best_acc = 0.0
        save_dir = os.path.join(os.getcwd(), 'weights', 'best')
        os.makedirs(save_dir, exist_ok=True)

        for epoch in range(args.epochs):
            t_loss, t_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
            v_loss, v_acc = evaluate(model, val_loader, criterion, device)
            
            print(f"Epoch {epoch+1}: Val Acc {v_acc:.2f}%")
            log_metrics({
                "Train Loss": t_loss,
                "Train Acc": t_acc,
                "Val Loss": v_loss,
                "Val Acc": v_acc
            }, step=epoch)

            if v_acc > best_acc:
                best_acc = v_acc
                save_path = os.path.join(save_dir, args.ckpt)
                torch.save(model.state_dict(), save_path)
                print(f"已保存最佳模型至 {save_path}")

    elif args.mode == 'eval':
        load_path = os.path.join(os.getcwd(), 'weights', 'best', args.ckpt)
        print(f"正在从 {load_path} 加载权重...")
        model.load_state_dict(torch.load(load_path))
        _, acc = evaluate(model, val_loader, criterion, device)
        print(f"验证准确率: {acc:.2f}%")

if __name__ == '__main__':
    main()