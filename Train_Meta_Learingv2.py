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

# ================= 0. 定义梯度反转层 (关键新增) =================

class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # 反向传播时，将梯度取反并乘以强度 alpha
        output = grad_output.neg() * ctx.alpha
        return output, None

def grad_reverse(x, alpha=1.0):
    return GradientReversal.apply(x, alpha)

# ================= 1. 数据加载与预处理 (保持不变) =================

def load_all_simulink_data(data_dir):
    mat_files = glob.glob(os.path.join(data_dir, "*.mat"))
    mat_files.sort()
    print(f"Found {len(mat_files)} mat files in {data_dir}")
    
    tasks = []
    for f_path in mat_files:
        try:
            mat_contents = scipy.io.loadmat(f_path, squeeze_me=True)
            def get_data(key):
                d = mat_contents[key]
                d = np.array(d, dtype=np.float32)
                if d.ndim == 1: d = d[:, np.newaxis]
                elif d.ndim == 2 and d.shape[0] < d.shape[1]: d = d.T
                return d

            q = get_data('q')
            q_dot = get_data('q_dot')
            mcg = get_data('MCG')
            p1 = get_data('P1') 
            p2 = get_data('P2') 
            tau_load = get_data('tau_load')
            
            X = np.column_stack((q, q_dot, mcg, p1, p2))
            Y = tau_load
            
            tasks.append({
                'filename': os.path.basename(f_path),
                'X': torch.from_numpy(X),
                'Y': torch.from_numpy(Y)
            })
            print(f"Loaded {os.path.basename(f_path)}: X shape={X.shape}, Y shape={Y.shape}")
        except Exception as e:
            print(f"Error loading {f_path}: {e}")
    return tasks

def normalize_tasks(tasks):
    all_X = [t['X'] for t in tasks]
    all_Y = [t['Y'] for t in tasks]
    
    if not all_X: return tasks, (0,1,0,1)

    all_X_cat = torch.cat(all_X, dim=0)
    all_Y_cat = torch.cat(all_Y, dim=0)
    
    X_mean = all_X_cat.mean(dim=0)
    X_std = all_X_cat.std(dim=0) + 1e-8
    Y_mean = all_Y_cat.mean(dim=0)
    Y_std = all_Y_cat.std(dim=0) + 1e-8
    
    print("\nData Statistics (Normalized):")
    print(f"X Mean: {X_mean[:3]}... (showing first 3 dims)")
    
    for t in tasks:
        t['X'] = (t['X'] - X_mean) / X_std
        t['Y'] = (t['Y'] - Y_mean) / Y_std
        
    return tasks, (X_mean, X_std, Y_mean, Y_std)

# ================= 2. 模型定义 (保持 Spectral Norm) =================

class SimpleNN(nn.Module):
    def __init__(self, input_dim=20, output_dim=4):
        super(SimpleNN, self).__init__()
        # 使用 Spectral Norm 保证 Lipschitz 连续性 (Neural-Fly 核心)
        self.fc1 = spectral_norm(nn.Linear(input_dim, 64))
        self.fc2 = spectral_norm(nn.Linear(64, 32))
        self.fc3 = spectral_norm(nn.Linear(32, output_dim))
        
    def forward(self, x, params=None):
        if params is None:
            x = torch.tanh(self.fc1(x))
            x = torch.tanh(self.fc2(x))
            x = self.fc3(x)
        else:
            # MAML 兼容性保留
            x = torch.tanh(F.linear(x, params['fc1.weight'], params['fc1.bias']))
            x = torch.tanh(F.linear(x, params['fc2.weight'], params['fc2.bias']))
            x = F.linear(x, params['fc3.weight'], params['fc3.bias'])
        return x

class HNetwork(nn.Module):
    def __init__(self, input_dim=4, num_classes=10):
        super(HNetwork, self).__init__()
        # H-Network 作为判别器，不需要 Spectral Norm，它可以尽可能强
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, num_classes)
        
    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

# ================= 3. MAML 训练循环 (对抗模式修改) =================

def train_maml_simulink(tasks, num_epochs=1000, output_dim=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    input_dim = tasks[0]['X'].shape[1]
    print(f"Detected Input Dim: {input_dim}")
    
    model = SimpleNN(input_dim=input_dim, output_dim=output_dim).to(device)
    num_tasks = len(tasks)
    h_net = HNetwork(input_dim=output_dim, num_classes=num_tasks).to(device) # num_classes 设为实际任务数
    
    loss_fn = nn.MSELoss()
    
    # 联合优化器
    meta_optimizer = optim.Adam(model.parameters(), lr=0.001)
    h_optimizer = optim.Adam(h_net.parameters(), lr=0.001)
    
    current_a_star = torch.zeros((num_tasks, output_dim), device=device)
    loss_history = []
    
    print("Start Adversarial Meta Training (DAIML Mode) ...")
    
    for epoch in range(num_epochs):
        meta_loss_accum = 0.0
        h_loss_accum = 0.0
        
        # 随着训练进行，逐渐增加对抗强度 alpha (0 -> 1)
        # 这有助于初期稳定训练，后期增强解耦
        p = float(epoch) / num_epochs
        alpha = 2.0 / (1.0 + np.exp(-10 * p)) - 1
        
        sample_size = min(4, len(tasks))
        sampled_task_indices = random.sample(range(len(tasks)), sample_size)
        
        meta_optimizer.zero_grad()
        h_optimizer.zero_grad()
        
        for task_idx in sampled_task_indices:
            task = tasks[task_idx]
            X_all = task['X'].to(device)
            Y_all = task['Y'].to(device)
            
            x_query, x_support, y_query, y_support = train_test_split(X_all, Y_all, test_size=0.2, shuffle=True)
            
            # --- Inner Loop (Compute a) ---
            phi_support = model(x_support) 
            numerator = torch.sum(phi_support * y_support, dim=0)
            denominator = torch.sum(phi_support ** 2, dim=0) + 1e-8
            a_instant = numerator / denominator

            with torch.no_grad():
                updated_val = current_a_star[task_idx] + 0.1 * (a_instant - current_a_star[task_idx])
                current_a_star[task_idx].copy_(updated_val)
            
            a_final = current_a_star[task_idx].clone().detach()

            # --- Outer Loop (Compute Loss) ---
            phi_query = model(x_query)
            pred_y = phi_query * a_final
            
            # 1. 回归 Loss (SimpleNN 想最小化它)
            task_loss = loss_fn(pred_y, y_query)
            
            # 2. 对抗分类 Loss (Adversarial Class Loss)
            # 关键点：梯度反转
            # - 对于 H-Net: 它接收正梯度，努力降低 Loss (分对任务)
            # - 对于 SimpleNN: 它接收负梯度，努力升高 Loss (骗过 H-Net)
            phi_reversed = grad_reverse(phi_query, alpha=alpha) 
            class_logits = h_net(phi_reversed)
            
            class_target = torch.full((x_query.shape[0],), task_idx, dtype=torch.long, device=device)
            class_loss = F.cross_entropy(class_logits, class_target)
            
            meta_loss_accum += task_loss.item()
            h_loss_accum += class_loss.item()
            
            # 联合 Loss
            # 注意：这里的 + 号依然保留，反转逻辑在 grad_reverse 内部发生了
            # 权重 0.1 可以根据需要调整，Neural-Fly 论文中这个权重叫 lambda
            total_loss = task_loss + 0.1 * class_loss
            total_loss.backward()
            
        meta_optimizer.step()
        h_optimizer.step()
        
        loss_history.append(meta_loss_accum)
        
        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch + 1}/{num_epochs}] | Alpha: {alpha:.2f} | Reg Loss: {meta_loss_accum:.4f} | Adv Class Loss: {h_loss_accum:.4f}')

    # 保存与绘图
    if not os.path.exists("model"): os.makedirs("model")
    torch.save(model.state_dict(), "model/model_metav2.pth")
    print("Model saved as model_metav2.pth")
    
    if not os.path.exists("figure"): os.makedirs("figure")
    plt.figure()
    plt.plot(loss_history)
    plt.title('Adversarial Meta Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Regression Loss')
    plt.savefig('figure/train_meta_lossv2.png')
    
    # t-SNE Visualization
    try:
        a_final_np = current_a_star.cpu().numpy()
        perp = min(num_tasks-1, 5) if num_tasks > 1 else 1
        if num_tasks > 1:
            tsne = TSNE(n_components=2, perplexity=perp, random_state=42)
            X_embedded = tsne.fit_transform(a_final_np)
            
            plt.figure(figsize=(8, 6))
            plt.grid(True)
            colors = plt.cm.jet(np.linspace(0, 1, num_tasks))
            
            for i in range(num_tasks):
                label_name = tasks[i]['filename'].replace('.mat', '')
                plt.scatter(X_embedded[i, 0], X_embedded[i, 1], 
                            label=label_name, s=100, color=colors[i])
            
            plt.xlabel('Dim 1')
            plt.ylabel('Dim 2')
            plt.title('t-SNE of Task Parameters (a) [Adversarial]')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.savefig('figure/ftsne_a_star_metav2.png')
            print("t-SNE plot saved.")
    except Exception as e:
        print(f"Skipping t-SNE: {e}")

# ================= 4. 主程序入口 =================

if __name__ == "__main__":
    DATA_DIR = './simulink_data/train_data'
    if not os.path.exists(DATA_DIR):
        print(f"Directory {DATA_DIR} does not exist.")
    else:
        tasks_data = load_all_simulink_data(DATA_DIR)
        if len(tasks_data) > 0:
            tasks_data, stats = normalize_tasks(tasks_data)
            if not os.path.exists("model"): os.makedirs("model")
            torch.save({
                'X_mean': stats[0], 'X_std': stats[1],
                'Y_mean': stats[2], 'Y_std': stats[3]
            }, "model/normalization_statsv2.pth")
            
            train_maml_simulink(tasks_data, num_epochs=2000, output_dim=4)
        else:
            print("No data found.")