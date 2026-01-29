"""
全局路径配置文件
"""
import os

# 工作区根目录
WORKSPACE_ROOT = "/work/rappie/RAPPIE-main"

# 数据集根目录
DATASET_ROOT = os.path.join(WORKSPACE_ROOT, "RAPPIE/dataset")

# 数据集路径映射
DATASET_PATHS = {
    'twitter_glm': {
        'train': os.path.join(DATASET_ROOT, "twitter_glm/Train_en_yw.txt"),
        'test': os.path.join(DATASET_ROOT, "twitter_glm/Test_yw.txt"),
        'valid': os.path.join(DATASET_ROOT, "twitter_glm/Vaild_yw.txt"),
        'role_features': os.path.join(DATASET_ROOT, "twitter_glm/role_features.pkl"),
        'stance_vectors': os.path.join(DATASET_ROOT, "twitter_glm/user_stance_vectors.pkl"),
        'batch_cache': os.path.join(DATASET_ROOT, "twitter_glm/batch_cache")
    },
    'twitter_qwen': {
        'train': os.path.join(DATASET_ROOT, "twitter_qwen/Train_en_yw.txt"),
        'test': os.path.join(DATASET_ROOT, "twitter_qwen/Test_n_yw.txt"),
        'valid': os.path.join(DATASET_ROOT, "twitter_qwen/Vaild_yw.txt"),
        'stance_vectors': os.path.join(DATASET_ROOT, "twitter_qwen/user_stance_vectors.pkl"),
        'batch_cache': os.path.join(DATASET_ROOT, "twitter_qwen/batch_cache")
    },
    'weibo_glm': {
        'train': os.path.join(DATASET_ROOT, "weibo_glm/train_y_en.txt"),
        'test': os.path.join(DATASET_ROOT, "weibo_glm/test_y.txt"),
        'stance_vectors': os.path.join(DATASET_ROOT, "weibo_glm/user_stance_vectors.pkl"),
    },
    'weibo_qwen': {
        'train': os.path.join(DATASET_ROOT, "weibo_qwen/train_y_en_qwen.txt"),
        'stance_vectors': os.path.join(DATASET_ROOT, "weibo_qwen/user_stance_vectors.pkl"),
    }
}

# LightGCN 图数据路径
LIGHTGCN_PATHS = {
    'twitter_glm': {
        'repost': os.path.join(WORKSPACE_ROOT, "LightGCN/twitter_glm/data/user_f/2_repost"),
        'comment': os.path.join(WORKSPACE_ROOT, "LightGCN/twitter_glm/data/user_f/3_comment"),
        'result': os.path.join(WORKSPACE_ROOT, "LightGCN/twitter_glm/result/user_f")
    },
    'twitter_qwen': {
        'repost': os.path.join(WORKSPACE_ROOT, "LightGCN/twitter_qwen/data/user_f/2_repost"),
        'comment': os.path.join(WORKSPACE_ROOT, "LightGCN/twitter_qwen/data/user_f/3_comment")
    },
    'weibo_glm': {
        'repost': os.path.join(WORKSPACE_ROOT, "LightGCN/weibo_glm/data/user_f/2_repost"),
        'comment': os.path.join(WORKSPACE_ROOT, "LightGCN/weibo_glm/data/user_f/3_comment")
    },
    'weibo_qwen': {
        'repost': os.path.join(WORKSPACE_ROOT, "LightGCN/weibo_qwen/data/user_f/2_repost"),
        'comment': os.path.join(WORKSPACE_ROOT, "LightGCN/weibo_qwen/data/user_f/3_comment")
    }
}

# 日志路径
LOGGER_PATH = os.path.join(WORKSPACE_ROOT, "logger")

# 模型路径（需根据实际情况修改）
MODEL_PATHS = {
    'chatglm': "/root/autodl-tmp/chatglm-6b",  # 示例路径
    'qwen': "/path/to/qwen-model"  # 需要配置
}

def get_dataset_path(dataset_name, file_type):
    """获取数据集文件路径"""
    return DATASET_PATHS.get(dataset_name, {}).get(file_type)

def get_lightgcn_path(dataset_name, view_type):
    """获取LightGCN图数据路径"""
    return LIGHTGCN_PATHS.get(dataset_name, {}).get(view_type)