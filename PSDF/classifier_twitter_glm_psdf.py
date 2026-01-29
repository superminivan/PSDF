# -*- encoding:utf-8 -*-
import os
import numpy as np
import torch
import math
import random
import argparse
import torch.nn as nn
import pickle
from einops import rearrange
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import classification_report
from optimizers import BertAdam
import pandas as pd
from cognitive_dissonance import CognitiveDissonanceModule
from dynamic_graph import ContagionDynamicGraph, DynamicGraphWrapper

# MODEL_PATH = "the path of [chatglm-6b]"
MODEL_PATH = "/root/autodl-tmp/chatglm-6b"

class ChatglmClassifierPSDF(nn.Module):
    """
    集成PSDF框架的分类器
    在原ChatglmClassifier基础上增加:
    1. 认知失调计算
    2. 动态图传播
    3. 失调特征融合
    """
    def __init__(self, args):
        super(ChatglmClassifierPSDF, self).__init__()
        emb_size = 2048
        dropout = args.dropout
        lstm_hidden_size = 200
        
        # ===== 原有模块 =====
        self.multi_head_attention1 = torch.nn.MultiheadAttention(emb_size, 8, dropout=dropout)
        self.multi_head_attention2 = torch.nn.MultiheadAttention(emb_size, 8, dropout=dropout)
        self.sigmoid = nn.Sigmoid()
        self.batchsize = args.batch_size
        self.labels_num = 7
        
        self.linear_adapter_i = torch.nn.Linear(4096, 2048)
        self.linear_adapter_r = torch.nn.Linear(4096, 2048)
        self.linear_adapter_u = torch.nn.Linear(4096, 2048)
        
        self.linear_adapter_sum1_1 = nn.Linear(2, 1)
        self.linear_adapter_sum1_2 = nn.Linear(4, 2)
        self.linear_adapter_sum1_3 = nn.Linear(6, 3)
        self.linear_adapter_sum1_4 = nn.Linear(8, 4)
        self.linear_adapter_sum1_5 = nn.Linear(10, 5)
        self.linear_adapter_sum1_6 = nn.Linear(12, 6)
        self.linear_adapter_sum1_7 = nn.Linear(14, 7)
        self.linear_adapter_sum1_8 = nn.Linear(16, 8)
        
        self.linear_1 = nn.Linear(in_features=emb_size, out_features=emb_size)
        self.linear_2 = nn.Linear(in_features=emb_size, out_features=emb_size)
        
        self.W_gs = torch.nn.Linear(emb_size, lstm_hidden_size)
        self.W_gr = torch.nn.Linear(emb_size, lstm_hidden_size)
        self.W_sum1 = torch.nn.Linear(emb_size, lstm_hidden_size)
        self.W_sum2 = torch.nn.Linear(emb_size, lstm_hidden_size)
        
        # ===== PSDF新增模块 =====
        self.use_psdf = args.use_psdf
        
        if self.use_psdf:
            # 认知失调模块
            self.dissonance_module = CognitiveDissonanceModule(
                embedding_dim=4096,
                stance_dim=2048,
                alpha=args.dissonance_alpha
            )
            
            # 失调特征融合层
            self.dissonance_fusion = nn.Sequential(
                nn.Linear(lstm_hidden_size + 1, lstm_hidden_size),  # +1 for dissonance
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            
            # 病毒载量调制层
            self.viral_modulation = nn.Sequential(
                nn.Linear(1, lstm_hidden_size),
                nn.Tanh()
            )
        
        # ===== 输出层 =====
        self.output_layer_1 = nn.Linear(emb_size, lstm_hidden_size)
        self.output_layer_2 = nn.Linear(lstm_hidden_size, self.labels_num)
        self.softmax = nn.LogSoftmax(dim=-1)
        self.criterion = nn.NLLLoss()
        
    def forward(self, inputs, label, user_r, role, user_history=None, user_stance=None):
        """
        前向传播 - 集成PSDF流程
        
        Args:
            inputs: [B, S, 4096] 帖子内容嵌入
            label: [B] 标签
            user_r: [B, 2, 4096] 用户关系嵌入
            role: [B, 2, 4096] 角色嵌入 (注意: 每个batch的role相同)
            user_history: [B, H, 4096] 用户历史(可选,用于在线计算立场)
            user_stance: [B, 2048] 预计算的立场向量(可选)
        
        Returns:
            loss: 损失值
            logits: [B, labels_num] 预测logits
            psdf_info: dict PSDF相关信息(用于分析)
        """
        batch_size = inputs.size(0)
        device = inputs.device
        
        # ===== 阶段一: 微观心理模拟 =====
        viral_load = None
        dissonance_value = None
        psdf_info = {}
        
        if self.use_psdf and (user_history is not None or user_stance is not None):
            # 1. 获取或生成立场向量
            if user_stance is None:
                # 在线生成(训练时)
                v_stance = self.dissonance_module.generate_user_profile(user_history)
            else:
                # 使用预计算的立场(测试时更快)
                v_stance = user_stance
            
            # 2. 获取内容向量
            v_content = torch.mean(inputs, dim=1)  # [B, 4096]
            
            # 3. 计算认知失调
            dissonance, similarity = self.dissonance_module.compute_dissonance(
                v_stance, v_content
            )
            dissonance_value = dissonance  # [B]
            
            # 4. 提取基础情绪
            base_emotion = self.dissonance_module.extract_base_emotion(inputs)
            
            # 5. 计算病毒载量
            viral_load = self.dissonance_module.compute_viral_load(
                dissonance, base_emotion
            )
            
            # 记录PSDF信息
            psdf_info = {
                'dissonance': dissonance.detach().cpu(),
                'viral_load': viral_load.detach().cpu(),
                'similarity': similarity.detach().cpu(),
                'base_emotion': base_emotion.detach().cpu()
            }
        
        # ===== 阶段二: 特征适配(与原模型对接) =====
        inputs = self.linear_adapter_i(inputs)  # [B, S, 2048]
        user_r = self.linear_adapter_u(user_r)  # [B, 2, 2048]
        role = self.linear_adapter_r(role)      # [B, 2, 2048]
        
        # 变换维度以适配注意力层
        inputs = rearrange(inputs, 'B S E -> S B E')  # [S, B, 2048]
        user_r = user_r.transpose(0, 1)               # [2, B, 2048]
        role = role.transpose(0, 1)                   # [2, B, 2048]
        
        # ===== 阶段三: 注意力融合(原RAPPIE流程) =====
        att_user_inputs = self.multi_head_attention1(user_r, inputs, inputs)[0]
        att_user_role = self.multi_head_attention2(user_r, role, role)[0]
        
        W_att_user_inputs = self.sigmoid(self.linear_1(att_user_inputs))
        W_att_user_role = self.sigmoid(self.linear_2(att_user_role))
        
        g_s = W_att_user_inputs * att_user_inputs
        g_r = W_att_user_role * att_user_role
        
        # 聚合操作
        sum1 = torch.cat((g_s, g_r), dim=0)  # [4, B, 2048]
        sum2 = torch.mul(g_s, g_r)            # [2, B, 2048]
        
        # 平均池化
        inputs = torch.mean(inputs.transpose(0, 1), dim=1)  # [B, 2048]
        g_s = torch.mean(g_s.transpose(0, 1), dim=1)        # [B, 2048]
        g_r = torch.mean(g_r.transpose(0, 1), dim=1)        # [B, 2048]
        sum1 = torch.mean(sum1.transpose(0, 1), dim=1)      # [B, 2048]
        sum2 = torch.mean(sum2.transpose(0, 1), dim=1)      # [B, 2048]
        
        # 删除以下整段动态维度调整代码
        # sum1 = sum1.transpose(0, 1)  # [2048, B]
        # if sum2.shape[0] == 1:
        #     sum1 = self.linear_adapter_sum1_1(sum1)
        # elif sum2.shape[0] == 2:
        #     sum1 = self.linear_adapter_sum1_2(sum1)
        # elif sum2.shape[0] == 3:
        #     sum1 = self.linear_adapter_sum1_3(sum1)
        # elif sum2.shape[0] == 4:
        #     sum1 = self.linear_adapter_sum1_4(sum1)
        # elif sum2.shape[0] == 5:
        #     sum1 = self.linear_adapter_sum1_5(sum1)
        # elif sum2.shape[0] == 6:
        #     sum1 = self.linear_adapter_sum1_6(sum1)
        # elif sum2.shape[0] == 7:
        #     sum1 = self.linear_adapter_sum1_7(sum1)
        # elif sum2.shape[0] == 8:
        #     sum1 = self.linear_adapter_sum1_8(sum1)
        
        # ===== 阶段四: MPOA输入构建 =====
        mpoa_input = self.W_gs(g_s) + self.W_gr(g_r) + self.W_sum1(sum1) + self.W_sum2(sum2)
        # mpoa_input: [B, lstm_hidden_size=200]
        
        # ===== 阶段五: PSDF增强(如果启用) =====
        if self.use_psdf and dissonance_value is not None:
            # 方法1: 拼接失调值
            dissonance_feature = dissonance_value.unsqueeze(1)  # [B, 1]
            mpoa_with_dissonance = torch.cat([mpoa_input, dissonance_feature], dim=1)  # [B, 201]
            mpoa_input = self.dissonance_fusion(mpoa_with_dissonance)  # [B, 200]
            
            # 方法2: 病毒载量调制(可选)
            if viral_load is not None:
                viral_feature = self.viral_modulation(viral_load.unsqueeze(1))  # [B, 200]
                mpoa_input = mpoa_input + viral_feature  # 残差连接
        
        # ===== 阶段六: 分类输出 =====
        logits = self.output_layer_2(mpoa_input)  # [B, 7]
        loss = self.criterion(self.softmax(logits), label)
        
        return loss, logits, psdf_info


def main():
    def set_seed(seed=7):
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True

    def read_dataset(path):
        dataset = []
        with open(path, mode="r", encoding="utf-8") as f:
            for line_id, line in enumerate(f):
                line = line.strip('\n').split('\t')
                dataset.append(line)
        print("dataset:", len(dataset))
        return dataset

    def batch_loader(data, data_type, user_stances=None):
        def get_glm_emb(text, max_len):
            tokens = tokenizer([text], return_tensors="pt")["input_ids"].tolist()[0]
            if len(tokens) > max_len:
                tokens = tokens[:max_len - 2] + tokens[-2:]
            while len(tokens) < max_len:
                tokens.append(3)
            emb = Chatglm.transformer(**{"input_ids": torch.tensor(tokens).unsqueeze(0).to(device)},
                                      output_hidden_states=True).last_hidden_state
            return emb.cpu().detach().squeeze()

        cache_base_dir = "/root/autodl-tmp/_y/"
        target_dir = os.path.join(cache_base_dir, data_type)
        
        if not os.path.exists(target_dir):
            os.makedirs(target_dir, exist_ok=True)
            print(f"Created cache directory: {target_dir}")
        
        first_batch_file = os.path.join(target_dir, "batch_0.pkl")

        if not os.path.exists(first_batch_file): 
            print("Generating cache to:", first_batch_file)
            
            tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
            Chatglm = AutoModel.from_pretrained(MODEL_PATH, trust_remote_code=True).half().to(device)
            Chatglm = Chatglm.eval()
            
            dataset = []
            texts = []
            random.shuffle(data)
            batch_id = 0
            
            for line_id, line in enumerate(data):
                if len(dataset) == batch_size or line_id == len(data)-1:
                    batch_file = os.path.join(target_dir, "batch_" + str(batch_id) + '.pkl')
                    
                    batch_inputs = torch.tensor([example[0].numpy() for example in dataset])
                    batch_label = torch.LongTensor([example[1] for example in dataset])
                    batch_user_r = torch.tensor([example[2].numpy() for example in dataset])
                    batch_role = torch.tensor([example[3].numpy() for example in dataset])
                    
                    # 新增: 保存立场向量
                    if args.use_psdf and user_stances is not None:
                        batch_stances = torch.stack([example[4] for example in dataset])
                        with open(batch_file, "wb") as f:
                            pickle.dump([batch_inputs, batch_label, batch_user_r, batch_role, batch_stances], f)
                    else:
                        with open(batch_file, "wb") as f:
                            pickle.dump([batch_inputs, batch_label, batch_user_r, batch_role], f)
                    
                    dataset = []
                    batch_id += 1
                
                label = int(line[columns["label"]])
                text = line[columns["text"]]
                if data_type == 'test':
                    texts.append((text, label))
                user_id = int(line[columns["user_id"]])
                
                user_r2 = user_r2_emb[user_id]
                user_r3 = user_r3_emb[user_id]
                user_r = torch.stack([user_r2, user_r3])
                role = role_emb
                inputs = get_glm_emb(text, 128)
                
                # 新增: 获取立场向量
                if args.use_psdf and user_stances is not None:
                    v_stance = user_stances.get(user_id, None)
                    if v_stance is not None:
                        if isinstance(v_stance, dict):
                            v_stance = torch.from_numpy(v_stance['vector'])
                        else:
                            v_stance = torch.from_numpy(v_stance) if isinstance(v_stance, np.ndarray) else v_stance
                    else:
                        v_stance = torch.zeros(2048)
                    dataset.append((inputs, label, user_r, role, v_stance))
                else:
                    dataset.append((inputs, label, user_r, role))
                
                if (line_id == len(data)-1 and data_type == 'test') or (line_id == len(data)-1 and data_type == "evaluate"):
                    batch_file = os.path.join(target_dir, "batch_" + str(batch_id) + '.pkl')
                    
                    batch_inputs = torch.tensor([example[0].numpy() for example in dataset])
                    batch_label = torch.LongTensor([example[1] for example in dataset])
                    batch_user_r = torch.tensor([example[2].numpy() for example in dataset])
                    batch_role = torch.tensor([example[3].numpy() for example in dataset])
                    
                    if args.use_psdf and user_stances is not None:
                        batch_stances = torch.stack([example[4] for example in dataset])
                        with open(batch_file, "wb") as f:
                            pickle.dump([batch_inputs, batch_label, batch_user_r, batch_role, batch_stances], f)
                    else:
                        with open(batch_file, "wb") as f:
                            pickle.dump([batch_inputs, batch_label, batch_user_r, batch_role], f)
                    
                    dataset = []
                    batch_id += 1
        
        # 读取batch
        for i in range(math.ceil(len(data)/batch_size)):
            read_file = os.path.join(target_dir, "batch_" + str(i) + ".pkl")
            
            with open(read_file, "rb") as f:
                batch_data = pickle.load(f)
                
                if args.use_psdf and len(batch_data) == 5:
                    inputs, label, user_r, role, stances = batch_data
                    inputs = inputs.type(torch.float32)
                    user_r = user_r.type(torch.float32)
                    role = role.type(torch.float32)
                    stances = stances.type(torch.float32)
                    yield inputs.to(device), label.to(device), user_r.to(device), role.to(device), stances.to(device)
                else:
                    inputs, label, user_r, role = batch_data
                    inputs = inputs.type(torch.float32)
                    user_r = user_r.type(torch.float32)
                    role = role.type(torch.float32)
                    yield inputs.to(device), label.to(device), user_r.to(device), role.to(device), None

    def evaluate(args, is_test, user_stances=None):
        if is_test:
            dataset = read_dataset(args.dataset + "/Test_yw.txt")[1:]
            data_type = "test"
        else:
            dataset = read_dataset(args.dataset + "/Vaild_yw.txt")[1:]
            data_type = "evaluate"

        instances_num = len(dataset)
        if is_test:
            logger("The number of evaluation instances: ", instances_num)

        correct = 0
        model.eval()
        pred_all = []
        gold_all = []
        
        # PSDF分析数据
        all_dissonance = []
        all_viral_load = []
        
        for batch_data in batch_loader(dataset, data_type, user_stances):
            if args.use_psdf and len(batch_data) == 5:
                inputs_batch, label_batch, user_r_batch, batch_role, stances_batch = batch_data
            else:
                inputs_batch, label_batch, user_r_batch, batch_role = batch_data[:4]
                stances_batch = None
            
            with torch.no_grad():
                loss, logits, psdf_info = model(
                    inputs_batch, label_batch, user_r_batch, batch_role,
                    user_stance=stances_batch
                )
            
            # 收集PSDF信息
            if args.use_psdf and psdf_info:
                all_dissonance.extend(psdf_info['dissonance'].tolist())
                all_viral_load.extend(psdf_info['viral_load'].tolist())
            
            logits = nn.Softmax(dim=1)(logits)
            pred = torch.argmax(logits, dim=1)
            gold = label_batch
            pred_all.extend(pred.cpu().numpy().tolist())
            gold_all.extend(gold.cpu().numpy().tolist())
            correct += torch.sum(pred == gold).item()
        
        logger(classification_report(gold_all, pred_all, digits=3))
        
        # PSDF统计
        if args.use_psdf and all_dissonance:
            logger(f"Avg Dissonance: {np.mean(all_dissonance):.4f}")
            logger(f"Avg Viral Load: {np.mean(all_viral_load):.4f}")

    def save_model(model, model_path):
        # 创建输出目录(如果不存在)
        output_dir = os.path.dirname(model_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        if hasattr(model, "module"):
            torch.save(model.module.state_dict(), model_path)
        else:
            torch.save(model.state_dict(), model_path)

    def load_model(model, model_path):
        if hasattr(model, "module"):
            model.module.load_state_dict(torch.load(model_path, map_location='cpu'), strict=False)
        else:
            model.load_state_dict(torch.load(model_path, map_location='cpu'), strict=False)
        return model

    # ===== 参数解析 =====
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output_model_path", default="../other/classifier_model_psdf.bin", type=str)
    parser.add_argument("--dataset", default="../data", type=str)
    parser.add_argument("--emo_vec_path", type=str, default="other/emo_vector.json")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--high_encoder", choices=["bi-lstm", "lstm", "none"], default="bi-lstm")
    parser.add_argument("--pooling", choices=["mean", "max", "first", "last", "attention", "multi-head"], default="mean")
    parser.add_argument("--learning_rate", type=float, default=7e-6)
    parser.add_argument("--weight_decay_rate", type=float, default=1e-2)
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--epochs_num", type=int, default=15)
    parser.add_argument("--report_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=3)
    
    # PSDF新增参数
    parser.add_argument("--use_psdf", action="store_true", help="Enable PSDF framework")
    parser.add_argument("--beta", type=float, default=0.5, help="Contagion strength coefficient")
    parser.add_argument("--dissonance_alpha", type=float, default=0.5, help="Dissonance modulation coefficient")
    parser.add_argument("--stance_vector_path", type=str, default="dataset/twitter_glm/user_stance_vectors.pkl")
    
    args = parser.parse_args()

    # ===== 日志初始化 =====
    root = '../logger/'
    file_name = root + 'logger_psdf.txt'
    os.makedirs(root, exist_ok=True)
    log_file = open(file_name, 'a', encoding='utf-8')

    def logger(*args_log):
        str_list = " ".join([str(arg) for arg in args_log])
        print(str_list)
        log_file.write(str_list + '\n')
        log_file.flush()
    
    logger(args)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    # ===== 加载立场向量 =====
    user_stances = None
    if args.use_psdf and os.path.exists(args.stance_vector_path):
        with open(args.stance_vector_path, 'rb') as f:
            user_stances = pickle.load(f)
        logger(f"Loaded {len(user_stances)} user stance vectors from {args.stance_vector_path}")
    elif args.use_psdf:
        logger(f"WARNING: PSDF enabled but stance vectors not found at {args.stance_vector_path}")
        logger("Will run in degraded mode without stance information")

    # ===== 模型初始化 =====
    model = ChatglmClassifierPSDF(args)
    model = model.to(device)

    # ===== 训练 =====
    logger("Start training with PSDF framework" if args.use_psdf else "Start training (baseline)")
    
    path2 = "dataset/twitter_glm/user_embedding_repost_r.pkl"
    path3 = "dataset/twitter_glm/user_embedding_comment_r.pkl"
    file2 = open(path2, "rb")
    file3 = open(path3, "rb")
    role_file = open("dataset/twitter_glm/role_features.pkl", "rb")
    user_r2_emb = pickle.load(file2).cpu().detach()
    user_r3_emb = pickle.load(file3).cpu().detach()
    role_emb = torch.from_numpy(pickle.load(role_file)).cpu().detach()
    file2.close()
    file3.close()
    role_file.close()
    
    dataset = read_dataset(args.dataset + "/Train_en_yw.txt")
    columns = dict(zip(dataset[0], range(len(dataset[0]))))
    instances_num = len(dataset) - 1
    batch_size = args.batch_size

    logger("Batch size: ", batch_size)
    logger("The number of training instances:", instances_num)

    param_optimizer = list(model.named_parameters())
    no_decay = ['bias', 'gamma', 'beta']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 'weight_decay_rate': 0.01},
        {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay_rate': 0.0}
    ]
    train_steps = int(instances_num * args.epochs_num / batch_size) + 1
    optimizer = BertAdam(optimizer_grouped_parameters, lr=args.learning_rate, warmup=args.warmup, t_total=train_steps)
    
    total_loss = 0.
    for epoch in range(1, args.epochs_num + 1):
        model.train()
        data_type = "train"
        
        for i, batch_data in enumerate(batch_loader(dataset[1:], data_type, user_stances)):
            if args.use_psdf and len(batch_data) == 5:
                inputs_batch, label_batch, user_r_batch, batch_role, stances_batch = batch_data
            else:
                inputs_batch, label_batch, user_r_batch, batch_role = batch_data[:4]
                stances_batch = None
            
            model.zero_grad()
            loss, logits, psdf_info = model(
                inputs_batch, label_batch, user_r_batch, batch_role,
                user_stance=stances_batch
            )
            
            if torch.cuda.device_count() > 1:
                loss = torch.mean(loss)
            total_loss += loss.item()
            
            if (i + 1) % args.report_steps == 0:
                logger("Epoch id: {}, Training steps: {}, Avg loss: {:.3f}".format(
                    epoch, i + 1, total_loss / args.report_steps
                ))
                total_loss = 0.

            loss.backward()
            optimizer.step()
        
        evaluate(args, False, user_stances)
        save_model(model, args.output_model_path)

    # ===== 评估 =====
    logger("Test set evaluation.")
    model = load_model(model, args.output_model_path)
    evaluate(args, True, user_stances)
    log_file.close()

if __name__ == "__main__":
    main()
