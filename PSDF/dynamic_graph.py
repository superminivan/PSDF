# -*- encoding:utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp
import numpy as np

class ContagionDynamicGraph(nn.Module):
    """
    情绪传染驱动的动态图模块 - PSDF宏观层面
    
    功能:
    1. 根据节点的病毒载量动态调整边权重
    2. 执行带传染效应的图卷积
    3. 模拟高情绪强度节点的放大效应
    """
    def __init__(self, num_users, num_items, embedding_dim, beta=0.5, num_layers=3):
        super(ContagionDynamicGraph, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.beta = beta  # 传染强度系数
        self.num_layers = num_layers
        
        # 用户和项目的嵌入
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # 初始化嵌入
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
        
        # 动态权重调制层
        self.weight_modulator = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def update_edge_weights(self, base_adj_matrix, node_viral_loads):
        """
        动态更新边权重
        
        公式: W_new[i,j] = W_old[i,j] × (1 + β × Viral_Load[i])
        
        Args:
            base_adj_matrix: scipy.sparse 基础邻接矩阵
            node_viral_loads: [num_nodes] 每个节点的病毒载量
            
        Returns:
            dynamic_adj_matrix: scipy.sparse 动态邻接矩阵
        """
        # 转换为COO格式便于操作
        adj_coo = base_adj_matrix.tocoo()
        
        # 获取边的源节点索引
        row_indices = adj_coo.row
        
        # 计算调制因子
        if node_viral_loads is not None:
            modulation = 1.0 + self.beta * node_viral_loads[row_indices]
            # 应用调制
            new_data = adj_coo.data * modulation.cpu().numpy()
        else:
            new_data = adj_coo.data
        
        # 构造新的稀疏矩阵
        dynamic_adj = sp.coo_matrix(
            (new_data, (adj_coo.row, adj_coo.col)),
            shape=adj_coo.shape
        )
        
        return dynamic_adj
    
    def normalize_adj_matrix(self, adj_matrix):
        """
        对邻接矩阵进行归一化处理
        
        Args:
            adj_matrix: scipy.sparse 邻接矩阵
            
        Returns:
            normalized_adj: scipy.sparse 归一化后的邻接矩阵
        """
        # 计算度矩阵
        rowsum = np.array(adj_matrix.sum(1))
        d_inv_sqrt = np.power(rowsum, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
        d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
        
        # D^(-1/2) * A * D^(-1/2)
        normalized_adj = d_mat_inv_sqrt.dot(adj_matrix).dot(d_mat_inv_sqrt)
        
        return normalized_adj
    
    def sparse_mx_to_torch_sparse(self, sparse_mx):
        """将scipy稀疏矩阵转换为torch稀疏张量"""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(
            np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
        )
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse.FloatTensor(indices, values, shape)
    
    def propagate_with_contagion(self, base_graph, node_features, viral_loads=None):
        """
        执行带情绪传染的图传播
        
        Args:
            base_graph: torch.sparse 基础图结构
            node_features: [num_nodes, embedding_dim] 节点特征
            viral_loads: [num_nodes] 病毒载量(可选)
            
        Returns:
            propagated_features: [num_nodes, embedding_dim] 传播后的特征
        """
        device = node_features.device
        
        # 如果有病毒载量,更新图结构
        if viral_loads is not None:
            # 转换为scipy格式
            base_graph_scipy = self._torch_sparse_to_scipy(base_graph)
            
            # 动态更新边权重
            dynamic_graph = self.update_edge_weights(base_graph_scipy, viral_loads)
            
            # 归一化
            dynamic_graph = self.normalize_adj_matrix(dynamic_graph)
            
            # 转回torch
            graph_to_use = self.sparse_mx_to_torch_sparse(dynamic_graph).to(device)
        else:
            graph_to_use = base_graph
        
        # 多层图卷积传播
        all_embeddings = [node_features]
        
        for layer in range(self.num_layers):
            # 图卷积: H' = A * H
            node_features = torch.sparse.mm(graph_to_use, node_features)
            all_embeddings.append(node_features)
        
        # 聚合所有层的嵌入(类似LightGCN)
        final_embeddings = torch.stack(all_embeddings, dim=0)
        final_embeddings = torch.mean(final_embeddings, dim=0)
        
        return final_embeddings
    
    def _torch_sparse_to_scipy(self, torch_sparse_tensor):
        """将torch稀疏张量转换为scipy稀疏矩阵"""
        indices = torch_sparse_tensor.indices().cpu().numpy()
        values = torch_sparse_tensor.values().cpu().numpy()
        shape = torch_sparse_tensor.shape
        
        scipy_sparse = sp.coo_matrix(
            (values, (indices[0], indices[1])),
            shape=shape
        )
        
        return scipy_sparse
    
    def forward(self, user_ids, item_ids, base_graph, viral_loads=None):
        """
        前向传播
        
        Args:
            user_ids: [batch_size] 用户ID
            item_ids: [batch_size] 项目ID
            base_graph: torch.sparse 基础图
            viral_loads: [num_users] 用户的病毒载量
            
        Returns:
            user_embeddings: [batch_size, embedding_dim]
            item_embeddings: [batch_size, embedding_dim]
        """
        # 获取所有节点的初始嵌入
        all_users_emb = self.user_embedding.weight
        all_items_emb = self.item_embedding.weight
        
        # 拼接用户和项目嵌入
        all_embeddings = torch.cat([all_users_emb, all_items_emb], dim=0)
        
        # 扩展病毒载量到所有节点(项目的载量设为0)
        if viral_loads is not None:
            item_viral_loads = torch.zeros(self.num_items, device=viral_loads.device)
            full_viral_loads = torch.cat([viral_loads, item_viral_loads], dim=0)
        else:
            full_viral_loads = None
        
        # 带传染的图传播
        final_embeddings = self.propagate_with_contagion(
            base_graph, all_embeddings, full_viral_loads
        )
        
        # 分离用户和项目嵌入
        users_emb_final = final_embeddings[:self.num_users]
        items_emb_final = final_embeddings[self.num_users:]
        
        # 获取batch的嵌入
        user_embeddings = users_emb_final[user_ids]
        item_embeddings = items_emb_final[item_ids]
        
        return user_embeddings, item_embeddings


class DynamicGraphWrapper:
    """
    包装器类,用于替换原有的数据加载器
    在不修改大量原代码的情况下注入动态图功能
    """
    def __init__(self, base_dataloader, beta=0.5):
        self.base_loader = base_dataloader
        self.beta = beta
        self.viral_loads = None
        
    def set_viral_loads(self, viral_loads):
        """设置当前batch的病毒载量"""
        self.viral_loads = viral_loads
    
    def getSparseGraph(self):
        """
        覆盖原方法,返回动态加权的图
        
        Returns:
            dynamic_graph: torch.sparse 动态图
        """
        # 获取基础图
        base_graph = self.base_loader.getSparseGraph()
        
        # 如果没有病毒载量,直接返回基础图
        if self.viral_loads is None:
            return base_graph
        
        # 转换为scipy格式便于操作
        indices = base_graph.indices().cpu().numpy()
        values = base_graph.values().cpu().numpy()
        shape = base_graph.shape
        
        base_graph_scipy = sp.coo_matrix(
            (values, (indices[0], indices[1])),
            shape=shape
        )
        
        # 动态调整边权重
        row_indices = base_graph_scipy.row
        modulation = 1.0 + self.beta * self.viral_loads.cpu().numpy()[row_indices]
        new_values = base_graph_scipy.data * modulation
        
        dynamic_graph_scipy = sp.coo_matrix(
            (new_values, (base_graph_scipy.row, base_graph_scipy.col)),
            shape=shape
        )
        
        # 归一化
        rowsum = np.array(dynamic_graph_scipy.sum(1))
        d_inv_sqrt = np.power(rowsum, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
        d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
        normalized_graph = d_mat_inv_sqrt.dot(dynamic_graph_scipy).dot(d_mat_inv_sqrt)
        
        # 转回torch
        normalized_graph = normalized_graph.tocoo()
        indices_torch = torch.from_numpy(
            np.vstack((normalized_graph.row, normalized_graph.col)).astype(np.int64)
        )
        values_torch = torch.from_numpy(normalized_graph.data)
        dynamic_graph_torch = torch.sparse.FloatTensor(
            indices_torch, values_torch, torch.Size(shape)
        )
        
        return dynamic_graph_torch