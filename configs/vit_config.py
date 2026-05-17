vit_config = {
    "project_name": "CV-Midterm-Task1",
    "experiment_name": "Swin_Transformer_Test",
    "model_name": "swin_t",        
    "num_classes": 37,
    "pretrained": True,
    "epochs": 10,
    "batch_size": 16,              
    "lr_head": 5e-4,               
    "lr_backbone": 1e-5,
    "checkpoint_path": "swin_t_best.pth"
}