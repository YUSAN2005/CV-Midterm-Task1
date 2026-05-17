import swanlab

def init_logger(config):
    """初始化 Swanlab 实验记录"""
    swanlab.init(
        project=config.get("project_name", "CV-Midterm"),
        name=config.get("experiment_name", "experiment"),
        config=config
    )

def log_metrics(metrics_dict, step):
    """记录指标到看板"""
    swanlab.log(metrics_dict, step=step)