import os
import glob
import scipy.io
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.nn.utils import spectral_norm
import random
from torch.nn import functional as F
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE

# ================= 1. 数据加载与预处理 =================

def load_all_simulink_data(data_dir):
    """
    读取 data_dir 下的所有 .mat 文件，并提取特征 X 和标签 Y。
    """
    mat_files = glob.glob(os.path.join(data_dir, "*.mat"))
    mat_files.sort()
    
    print(f"Found {len(mat_files)} mat files in {data_dir}")
    
    tasks = []
    
    for f_path in mat_files:
        try:
            mat_contents = scipy.io.loadmat(f_path, squeeze_me=True)
            
            def get_data(key):
                d = mat_contents[key]
                d = np.array(d, dtype=np.float32) # 确保是 numpy array 且 float32
                
                # 【优化 C】增强数据形状鲁棒性
                if d.ndim == 1:
                    d = d[:, np.newaxis] # (T,) -> (T, 1)
                elif d.ndim == 2 and d.shape[0] < d.shape[1]: 
                    d = d.T # (4, T) -> (T, 4)
                
                return d

            q = get_data('q')
            q_dot = get_data('q_dot')
            mcg = get_data('MCG')
            p1 = get_data('P1') 
            p2 = get_data('P2') 
            tau_load = get_data('tau_load')
            
            # 构建输入 X: [q, q_dot, mcg, p1, p2] 
            # 注意：需确保各变量行数一致，这里假设Simulink导出是对齐的
            X = np.column_stack((q, q_dot, mcg, p1, p2))
            Y = tau_load
            
            X_tensor = torch.from_numpy(X)
            Y_tensor = torch.from_numpy(Y)
            
            tasks.append({
                'filename': os.path.basename(f_path),
                'X': X_tensor,
                'Y': Y_tensor
            })
            
            print(f"Loaded {os.path.basename(f_path)}: X shape={X_tensor.shape}, Y shape={Y_tensor.shape}")
            
        except Exception as e:
            print(f"Error loading {f_path}: {e}")
            
    return tasks

def normalize_tasks(tasks):
    """
    归一化处理
    """
    all_X = []
    all_Y = []
    for t in tasks:
        all_X.append(t['X'])
        all_Y.append(t['Y'])
    
    all_X_cat = torch.cat(all_X, dim=0)
    all_Y_cat = torch.cat(all_Y, dim=0)
    
    X_mean = all_X_cat.mean(dim=0)
    X_std = all_X_cat.std(dim=0) + 1e-8
    
    Y_mean = all_Y_cat.mean(dim=0)
    Y_std = all_Y_cat.std(dim=0) + 1e-8
    
    print("\nData Statistics:")
    print(f"X Mean: {X_mean}")
    print(f"X Std:  {X_std}")
    print(f"Y Mean: {Y_mean}")
    print(f"Y Std:  {Y_std}")
    print("Applying Normalization...")
    
    for t in tasks:
        t['X'] = (t['X'] - X_mean) / X_std
        t['Y'] = (t['Y'] - Y_mean) / Y_std
        
    return tasks, (X_mean, X_std, Y_mean, Y_std)

# ================= 2. 模型定义 =================

class SimpleNN(nn.Module):
    def __init__(self, input_dim=20, output_dim=4):
        super(SimpleNN, self).__init__()
        self.fc1 = spectral_norm(nn.Linear(input_dim, 64))
        self.fc2 = spectral_norm(nn.Linear(64, 32))
        self.fc3 = spectral_norm(nn.Linear(32, output_dim))
        # 【优化 B】移除 ReLU，改用 tanh 以适应动力学平滑性
        
    def forward(self, x, params=None):
        if params is None:
            # 正常前向传播
            x = torch.tanh(self.fc1(x))
            x = torch.tanh(self.fc2(x))
            x = self.fc3(x)
        else:
            # MAML 内部更新用的前向传播（使用传入权重）
            x = torch.tanh(F.linear(x, params['fc1.weight'], params['fc1.bias']))
            x = torch.tanh(F.linear(x, params['fc2.weight'], params['fc2.bias']))
            x = F.linear(x, params['fc3.weight'], params['fc3.bias'])
        return x

class HNetwork(nn.Module):
    def __init__(self, input_dim=4, num_classes=10):
        super(HNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, num_classes)
      
        
    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

# ================= 3. MAML 训练循环 =================

def train_maml_simulink(tasks, num_epochs=1000, output_dim=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    input_dim = tasks[0]['X'].shape[1]
    model = SimpleNN(input_dim=input_dim, output_dim=output_dim).to(device)
    
    num_tasks = len(tasks)
    h_net = HNetwork(input_dim=output_dim, num_classes=max(num_tasks, 2)).to(device)
    
    loss_fn = nn.MSELoss()
    
    # 联合优化参数
    # 如果要把 Class Loss 传给 SimpleNN，最好是联合优化，或者分开反向传播
    # 这里我们保留两个 optimizer，但注意 backward 的调用
    meta_optimizer = optim.Adam(model.parameters(), lr=0.001)
    h_optimizer = optim.Adam(h_net.parameters(), lr=0.001)
    
    current_a_star = torch.zeros((num_tasks, output_dim), device=device)
    loss_history = []
    
    print("Start Training ...")
    
    for epoch in range(num_epochs):
        meta_loss_accum = 0.0
        h_loss_accum = 0.0
        
        sample_size = min(4, len(tasks))
        sampled_task_indices = random.sample(range(len(tasks)), sample_size)
        
        # 清空梯度
        meta_optimizer.zero_grad()
        h_optimizer.zero_grad()
        
        for task_idx in sampled_task_indices:
            task = tasks[task_idx]
            X_all = task['X'].to(device)
            Y_all = task['Y'].to(device)
            
            # 划分
            x_query, x_support, y_query, y_support = train_test_split(X_all, Y_all, test_size=0.2, shuffle=True)
            
            # --- Inner Loop (Compute a) ---
            phi_support = model(x_support) 
            numerator = torch.sum(phi_support * y_support, dim=0)
            denominator = torch.sum(phi_support ** 2, dim=0) + 1e-8
            a_instant = numerator / denominator

            # Update persistent a_star (No Gradient)
            with torch.no_grad():
                updated_val = current_a_star[task_idx] + 0.1 * (a_instant - current_a_star[task_idx])
                current_a_star[task_idx].copy_(updated_val)
            
            # Get fixed a for this step
            a_final = current_a_star[task_idx].clone().detach()

            # --- Outer Loop (Compute Loss) ---
            phi_query = model(x_query)
            pred_y = phi_query * a_final
            
            # 1. Regression Task Loss
            task_loss = loss_fn(pred_y, y_query)
            
            # 2. H-Network Class Loss
            # 【优化 A】去掉 detach()，允许梯度传回 SimpleNN
            # 这样 SimpleNN 为了降低分类 Loss，会尝试生成更具辨识度的 phi 特征
            class_logits = h_net(phi_query) # 输入直接用 phi_query，带梯度
            class_target = torch.full((x_query.shape[0],), task_idx, dtype=torch.long, device=device)
            class_loss = F.cross_entropy(class_logits, class_target)
            
            # 累加 Loss (用于显示)
            meta_loss_accum += task_loss.item()
            h_loss_accum += class_loss.item()
            
            # 联合 Loss backward
            # 权重系数 0.1 用于平衡回归和分类任务
            total_loss = task_loss + 0.1 * class_loss
            total_loss.backward()
            
        # 所有 sampled tasks 的梯度累加后，执行一次更新
        meta_optimizer.step()
        h_optimizer.step()
        
        loss_history.append(meta_loss_accum)
        
        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch + 1}/{num_epochs}], Meta Loss: {meta_loss_accum:.4f}, Class Loss: {h_loss_accum:.4f}')

    # 保存与绘图
    if not os.path.exists("model"): os.makedirs("model")
    torch.save(model.state_dict(), "model/model_metav1.pth")
    print("Model saved as model_metav1.pth")
    
    if not os.path.exists("figure"): os.makedirs("figure")
    plt.figure()
    plt.plot(loss_history)
    plt.title('Meta Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig('figure/train_meta_lossv1.png')
    plt.show()

    # --- t-SNE Visualization ---
    # 【优化 D】确认 t-SNE 逻辑
    print("Generating t-SNE visualization for a_star parameters...")
    try:
        a_final_np = current_a_star.cpu().numpy()
        tsne = TSNE(n_components=2, perplexity=min(num_tasks-1, 5), random_state=42)
        X_embedded = tsne.fit_transform(a_final_np)
        
        plt.figure(figsize=(8, 6))
        plt.grid(True)
        colors = plt.cm.jet(np.linspace(0, 1, num_tasks))
        
        for i in range(num_tasks):
            label_name = tasks[i]['filename'].replace('.mat', '')
            plt.scatter(X_embedded[i, 0], X_embedded[i, 1], 
                        label=label_name, s=100, color=colors[i])
            
        plt.xlabel('Dim 1', fontsize=12)
        plt.ylabel('Dim 2', fontsize=12)
        plt.title('t-SNE of Adaptation Parameters (a)', fontsize=14)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
        plt.tight_layout()
        plt.savefig('figure/ftsne_a_star_metav1.png')
        plt.show()
        print("t-SNE plot saved.")
        
    except Exception as e:
        print(f"Skipping t-SNE due to error: {e}")

# ================= 4. 主程序入口 =================

if __name__ == "__main__":
    DATA_DIR = './simulink_data/train_data'
    
    if not os.path.exists(DATA_DIR):
        print(f"Directory {DATA_DIR} does not exist. Please create it and add .mat files.")
        os.makedirs(DATA_DIR)
    else:
        tasks_data = load_all_simulink_data(DATA_DIR)
        
        if len(tasks_data) > 0:
            tasks_data, (X_m, X_s, Y_m, Y_s) = normalize_tasks(tasks_data)
            
            if not os.path.exists("model"): os.makedirs("model")
            torch.save({
                'X_mean': X_m, 'X_std': X_s,
                'Y_mean': Y_m, 'Y_std': Y_s
            }, "model/normalization_statsv1.pth")
            
            train_maml_simulink(tasks_data, num_epochs=2000, output_dim=4)
        else:
            print("No data found.")