import subprocess
import itertools
import time
import re
import os

def run_grid_search(model_name="resnet34"):
    """
    全维度自动超参搜索逻辑
    """
    print(f"启动全维度自动超参搜索流水线 (核心模型: {model_name})...")
    
    lr_fc_list = [1e-3]          
    lr_bb_list = [1e-4, 1e-5]          
    epochs_list = [10, 15]             
    batch_size_list = [16, 32]         
    
    combinations = list(itertools.product(lr_fc_list, lr_bb_list, epochs_list, batch_size_list))
    total_runs = len(combinations)
    
    print(f"警告: 总计需要运行 {total_runs} 组实验。\n")
    
    results_record = {}
    
    for i, (lr_fc, lr_bb, epochs, bs) in enumerate(combinations, 1):
        experiment_name = f"{model_name}_fc{lr_fc}_bb{lr_bb}_ep{epochs}_bs{bs}"
        ckpt_name = f"{experiment_name}.pth"
        
        print("=" * 70)
        print(f"[{i}/{total_runs}] 正在执行: FC={lr_fc} | BB={lr_bb} | Ep={epochs} | BS={bs}")
        print("=" * 70)
        
        cmd = [
            "python", "main.py",
            "--mode", "train",
            "--model", model_name,
            "--pretrained",             
            "--lr_fc", str(lr_fc),
            "--lr_backbone", str(lr_bb),
            "--epochs", str(epochs),
            "--batch_size", str(bs),
            "--ckpt", ckpt_name         
        ]
        
        try:
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
            run_best_acc = 0.0
            
            for line in process.stdout:
                print(line, end="") 
                match = re.search(r'Val Acc (\d+\.\d+)%', line)
                if match:
                    current_acc = float(match.group(1))
                    if current_acc > run_best_acc:
                        run_best_acc = current_acc
                        
            process.wait()
            
            if process.returncode == 0:
                print(f"[{experiment_name}] 训练完成，最高准确率: {run_best_acc:.2f}%")
                results_record[experiment_name] = run_best_acc
            else:
                print(f"运行失败: {experiment_name}。")
                break 
                
            time.sleep(3) 
            
        except Exception as e:
            print(f"发生异常: {e}")
            break

    if results_record:
        print("超参数搜索最终结果:")
        sorted_results = sorted(results_record.items(), key=lambda x: x[1], reverse=True)
        for rank, (name, acc) in enumerate(sorted_results, 1):
            print(f"Top {rank}: {name:<35} -> {acc:.2f}%")