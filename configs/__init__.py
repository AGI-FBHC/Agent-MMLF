
import os
import yaml


def load_config(config_path=None):
    """
    加载 YAML 配置文件

    Args:
        config_path: 配置文件路径，默认为 configs/mmlf_config.yaml

    Returns:
        配置字典
    """
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            'mmlf_config.yaml'
        )

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    canonical_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'canonical_datasets.yaml')
    if os.path.exists(canonical_path):
        with open(canonical_path, 'r', encoding='utf-8') as f:
            canonical = yaml.safe_load(f)
        config.setdefault('datasets', {}).update(canonical.get('datasets', {}))

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def resolve_paths(obj):
        if isinstance(obj, str):
            return obj.replace('${PROJECT_ROOT}', project_root)
        elif isinstance(obj, dict):
            return {k: resolve_paths(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [resolve_paths(item) for item in obj]
        return obj

    config = resolve_paths(config)

    for dir_key in ['data_dir', 'processed_data_dir', 'checkpoints_dir', 'results_dir', 'figures_dir', 'logs_dir']:
        dir_path = config['project'].get(dir_key)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)

    return config


def get_dataset_config(config, dataset_name):
    """
    从配置中获取指定数据集的配置

    Args:
        config: 完整配置字典
        dataset_name: 数据集名称

    Returns:
        数据集配置字典
    """
    if dataset_name not in config['datasets']:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Available datasets: {list(config['datasets'].keys())}"
        )
    return config['datasets'][dataset_name]


def list_datasets(config):
    """
    列出所有可用的数据集

    Args:
        config: 完整配置字典

    Returns:
        数据集名称列表
    """
    return list(config['datasets'].keys())
