# -*- encoding:utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

class CognitiveDissonanceModule(nn.Module):
    """
    认知失调模块 - PSDF微观层面
    功能:
    1. 从用户历史生成立场向量
    2. 计算内容与立场的失调值
    3. 计算病毒载量(情绪传染强度)
    """
    def __init__(self, embedding_dim=4096, stance_dim=2048, alpha=0.5):
        super(CognitiveDissonanceModule, self).__init__()
        
        # 编码器
        self.content_encoder = nn.Linear(embedding_dim, stance_dim)
        self.stance_encoder = nn.Linear(embedding_dim, stance_dim)
        
        # 用户画像生成器(使用Transformer层聚合历史)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=stance_dim, 
            nhead=8, 
            dim_feedforward=2048,
            dropout=0.1,
            batch_first=True
        )
        self.profile_generator = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # 失调调制系数
        self.alpha = alpha
        
        # 情绪强度提取器
        self.emotion_extractor = nn.Sequential(
            nn.Linear(embedding_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
            nn.Sigmoid()  # 输出0-1的基础情绪强度
        )
        
        # 归一化层
        self.layer_norm = nn.LayerNorm(stance_dim)
        
    def generate_user_profile(self, user_history_emb):
        """
        从用户历史发帖生成立场向量
        
        Args:
            user_history_emb: [batch_size, seq_len, embedding_dim] 用户历史发帖嵌入
            
        Returns:
            v_stance: [batch_size, stance_dim] 立场向量
        """
        # 1. 编码历史帖子
        batch_size, seq_len, emb_dim = user_history_emb.shape
        history_encoded = self.stance_encoder(user_history_emb)  # [B, S, stance_dim]
        
        # 2. 使用Transformer聚合(模拟心理画像形成过程)
        profile_features = self.profile_generator(history_encoded)  # [B, S, stance_dim]
        
        # 3. 平均池化得到最终立场向量
        v_stance = torch.mean(profile_features, dim=1)  # [B, stance_dim]
        v_stance = self.layer_norm(v_stance)
        
        return v_stance
    
    def compute_dissonance(self, v_stance, v_content):
        """
        计算认知失调值
        
        Args:
            v_stance: [batch_size, stance_dim] 立场向量
            v_content: [batch_size, embedding_dim] 内容向量
            
        Returns:
            dissonance: [batch_size] 失调值 (0-2, 越高越冲突)
            similarity: [batch_size] 余弦相似度 (-1到1)
        """
        # 编码内容
        v_content_encoded = self.content_encoder(v_content)  # [B, stance_dim]
        v_content_encoded = self.layer_norm(v_content_encoded)
        
        # 计算余弦相似度
        similarity = F.cosine_similarity(v_stance, v_content_encoded, dim=-1)  # [B]
        
        # 失调值 = 1 - 相似度 (相似度范围-1到1, 失调值范围0到2)
        dissonance = 1.0 - similarity
        
        return dissonance, similarity
    
    def compute_viral_load(self, dissonance, base_emotion):
        """
        计算病毒载量(情绪传染强度)
        
        公式: I_final = I_base × (1 + α × δ)
        
        Args:
            dissonance: [batch_size] 失调值
            base_emotion: [batch_size] 基础情绪强度
            
        Returns:
            viral_load: [batch_size] 病毒载量
        """
        # 调制情绪强度
        viral_load = base_emotion * (1.0 + self.alpha * dissonance)
        
        # 截断到合理范围
        viral_load = torch.clamp(viral_load, min=0.0, max=3.0)
        
        return viral_load
    
    def extract_base_emotion(self, content_emb):
        """
        从内容嵌入中提取基础情绪强度
        
        Args:
            content_emb: [batch_size, seq_len, embedding_dim] 或 [batch_size, embedding_dim]
            
        Returns:
            emotion_intensity: [batch_size] 基础情绪强度
        """
        if len(content_emb.shape) == 3:
            # 如果是序列,先平均
            content_emb = torch.mean(content_emb, dim=1)
        
        emotion_intensity = self.emotion_extractor(content_emb).squeeze(-1)  # [B]
        
        return emotion_intensity
    
    def forward(self, content_emb, user_history_emb):
        """
        完整的认知失调计算流程
        
        Args:
            content_emb: [batch_size, seq_len, embedding_dim] 内容嵌入
            user_history_emb: [batch_size, history_len, embedding_dim] 用户历史
            
        Returns:
            dict: {
                'v_stance': 立场向量,
                'dissonance': 失调值,
                'viral_load': 病毒载量,
                'similarity': 相似度
            }
        """
        # 1. 生成立场向量
        v_stance = self.generate_user_profile(user_history_emb)
        
        # 2. 获取内容向量(平均池化)
        v_content = torch.mean(content_emb, dim=1) if len(content_emb.shape) == 3 else content_emb
        
        # 3. 计算失调
        dissonance, similarity = self.compute_dissonance(v_stance, v_content)
        
        # 4. 提取基础情绪
        base_emotion = self.extract_base_emotion(content_emb)
        
        # 5. 计算病毒载量
        viral_load = self.compute_viral_load(dissonance, base_emotion)
        
        return {
            'v_stance': v_stance,
            'dissonance': dissonance,
            'viral_load': viral_load,
            'similarity': similarity,
            'base_emotion': base_emotion
        }


class StanceVectorGenerator:
    """
    用于离线生成用户立场向量的工具类
    可选: 调用LLM生成描述性画像
    """
    def __init__(self, model_path=None, use_llm=False):
        self.use_llm = use_llm
        if use_llm and model_path:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True).half()
    
    def generate_profile_description(self, user_posts):
        """
        使用LLM生成用户画像描述(可选功能)
        
        Args:
            user_posts: List[str] 用户历史发帖文本
            
        Returns:
            profile_desc: str 画像描述
        """
        if not self.use_llm:
            return None
        
        # 构造Prompt
        prompt = f"""基于以下用户的历史发帖,生成一句话的用户立场画像描述:

用户发帖历史:
{chr(10).join(user_posts[:10])}  # 只取前10条

请生成一句简洁的描述,包括:
1. 政治/社会立场倾向
2. 关注的核心议题
3. 语言风格特点

画像描述:"""
        
        # 调用LLM(这里需要根据实际模型API调整)
        response = self.model.generate(prompt, max_length=100)
        
        return response
    
    def encode_posts_to_vector(self, posts_emb):
        """
        将帖子嵌入编码为立场向量
        
        Args:
            posts_emb: [num_posts, embedding_dim] 帖子嵌入
            
        Returns:
            stance_vector: [embedding_dim] 立场向量
        """
        # 简单平均(也可以用更复杂的聚合方法)
        stance_vector = torch.mean(posts_emb, dim=0)
        
        # 归一化
        stance_vector = F.normalize(stance_vector, p=2, dim=0)
        
        return stance_vector