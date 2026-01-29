# -*- encoding:utf-8 -*-
import os
import pickle
import torch
import argparse
from collections import defaultdict
from transformers import AutoTokenizer, AutoModel
from cognitive_dissonance import CognitiveDissonanceModule
import numpy as np

def read_dataset(path):
    """读取数据集"""
    dataset = []
    with open(path, mode="r", encoding="utf-8") as f:
        for line_id, line in enumerate(f):
            line = line.strip('\n').split('\t')
            dataset.append(line)
    return dataset

def extract_user_history(dataset, columns):
    """
    从数据集中提取每个用户的历史发帖
    
    Returns:
        user_posts: dict {user_id: [post1, post2, ...]}
    """
    user_posts = defaultdict(list)
    
    for line in dataset[1:]:  # 跳过表头
        user_id = int(line[columns["user_id"]])
        text = line[columns["text"]]
        user_posts[user_id].append(text)
    
    print(f"Extracted posts for {len(user_posts)} users")
    return user_posts

def get_glm_embedding(text, tokenizer, model, device, max_len=128):
    """获取文本的GLM嵌入"""
    tokens = tokenizer([text], return_tensors="pt")["input_ids"].tolist()[0]
    if len(tokens) > max_len:
        tokens = tokens[:max_len - 2] + tokens[-2:]
    while len(tokens) < max_len:
        tokens.append(3)
    
    with torch.no_grad():
        emb = model.transformer(
            **{"input_ids": torch.tensor(tokens).unsqueeze(0).to(device)},
            output_hidden_states=True
        ).last_hidden_state
    
    # 转换为float32以匹配后续模块
    return emb.cpu().float().squeeze()  # [seq_len, 4096]

def generate_stance_vectors(args):
    """
    为每个用户生成立场向量
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. 加载ChatGLM模型
    print(f"Loading ChatGLM from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    chatglm = AutoModel.from_pretrained(args.model_path, trust_remote_code=True).half().to(device)
    chatglm.eval()
    
    # 2. 加载认知失调模块(用于编码立场) - 使用float32
    print("Initializing Cognitive Dissonance Module...")
    dissonance_module = CognitiveDissonanceModule(
        embedding_dim=4096,
        stance_dim=2048,
        alpha=0.5
    ).to(device)
    # 确保模块使用float32
    dissonance_module = dissonance_module.float().eval()
    
    # 3. 读取数据集
    print(f"Reading dataset from {args.dataset_path}...")
    dataset = read_dataset(args.dataset_path)
    columns = dict(zip(dataset[0], range(len(dataset[0]))))
    
    # 4. 提取用户历史
    user_posts = extract_user_history(dataset, columns)
    
    # 5. 为每个用户生成立场向量
    print("Generating stance vectors...")
    user_stance_data = {}
    
    for user_id, posts in user_posts.items():
        if user_id % 100 == 0:
            print(f"Processing user {user_id}/{len(user_posts)}...")
        
        # 限制历史长度(避免内存溢出)
        posts_to_use = posts[:args.max_history]
        
        try:
            # 5.1 获取历史发帖的嵌入
            history_embeddings = []
            for post in posts_to_use:
                emb = get_glm_embedding(post, tokenizer, chatglm, device)
                # 平均池化到句子级别
                sentence_emb = torch.mean(emb, dim=0)  # [4096]
                history_embeddings.append(sentence_emb)
            
            if not history_embeddings:
                print(f"Warning: User {user_id} has no valid posts, skipping")
                continue
            
            # 5.2 堆叠成batch
            history_batch = torch.stack(history_embeddings).unsqueeze(0).to(device)  # [1, num_posts, 4096]
            
            # 5.3 生成立场向量
            with torch.no_grad():
                v_stance = dissonance_module.generate_user_profile(history_batch)  # [1, 2048]
            
            v_stance = v_stance.squeeze(0).cpu()  # [2048]
            
            # 5.4 可选: 生成描述性画像(这里省略LLM调用,用统计特征代替)
            profile_desc = f"User {user_id}: {len(posts)} posts, avg length {np.mean([len(p) for p in posts]):.1f}"
            
            # 5.5 保存
            user_stance_data[user_id] = {
                'vector': v_stance.numpy(),
                'profile': profile_desc,
                'num_posts': len(posts)
            }
        
        except Exception as e:
            print(f"Error processing user {user_id}: {e}")
            continue
    
    # 6. 保存到文件
    print(f"Saving {len(user_stance_data)} stance vectors to {args.output_path}...")
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, 'wb') as f:
        pickle.dump(user_stance_data, f)
    
    print("Done!")
    
    # 7. 输出统计信息
    all_vectors = np.array([data['vector'] for data in user_stance_data.values()])
    print(f"\nStatistics:")
    print(f"  Total users: {len(user_stance_data)}")
    print(f"  Vector shape: {all_vectors.shape}")
    print(f"  Vector mean norm: {np.mean(np.linalg.norm(all_vectors, axis=1)):.4f}")
    print(f"  Vector std norm: {np.std(np.linalg.norm(all_vectors, axis=1)):.4f}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, 
                        default="/root/autodl-tmp/rappie/RAPPIE-main/RAPPIE/dataset/twitter_glm/Train_en_yw.txt",
                        help="Path to training dataset")
    parser.add_argument("--model_path", type=str,
                        default="/root/autodl-tmp/chatglm-6b",
                        help="Path to ChatGLM model")
    parser.add_argument("--output_path", type=str,
                        default="dataset/twitter_glm/user_stance_vectors.pkl",
                        help="Path to save stance vectors")
    parser.add_argument("--max_history", type=int, default=10,
                        help="Maximum number of historical posts to use per user")
    
    args = parser.parse_args()
    
    generate_stance_vectors(args)

if __name__ == "__main__":
    main()