import os
import glob
import scipy.io
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.nn import functional as F
from torch.nn.utils import spectral_norm 

# ================= 配置区域 (已更新) =================
INPUT_DIM = 20   # [修改点] 4(q) + 4(q_dot) + 4(mcg) + 4(p1) + 4(p2) = 20
OUTPUT_DIM = 4   # 输出维度 (关节力矩 tau_load 的维度)
HIDDEN_DIM = 64  # 隐藏层维度
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 1. 模型定义 =================

class SimpleNN(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, output_dim=OUTPUT_DIM):
        super(SimpleNN, self).__init__()
        # [修改] 增加 spectral_norm 以匹配训练好的模型权重结构
        self.fc1 = spectral_norm(nn.Linear(input_dim, 64))
        self.fc2 = spectral_norm(nn.Linear(64, 32))
        self.fc3 = spectral_norm(nn.Linear(32, output_dim))

    def forward(self, x):
        x = x.view(x.shape[0], -1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)

# ================= 2. 可视化类 =================

class Visualizer:
    def __init__(self, save_dir='figure/predict_results'):
        self.save_dir = save_dir
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans'] 
        plt.rcParams['axes.unicode_minus'] = False

    def plot_comparison(self, y_true, y_pred, task_name="Task"):
        num_joints = y_true.shape[1]
        time_steps = np.arange(len(y_true))
        
        fig, axes = plt.subplots(num_joints, 1, figsize=(10, 2.5 * num_joints), sharex=True)
        if num_joints == 1: axes = [axes]
        
        for i in range(num_joints):
            ax = axes[i]
            ax.plot(time_steps, y_true[:, i], 'k-', linewidth=1.5, label='True Torque')
            ax.plot(time_steps, y_pred[:, i], 'r--', linewidth=1.5, label='Meta Prediction')
            ax.set_ylabel(f'Joint {i+1} (Nm)')
            ax.grid(True, linestyle='--', alpha=0.6)
            if i == 0: ax.legend(loc='upper right', fontsize='small')
            
            mse = np.mean((y_true[:, i] - y_pred[:, i])**2)
            ax.set_title(f'Joint {i+1} - MSE: {mse:.4f}')

        axes[-1].set_xlabel('Time Steps')
        plt.suptitle(f'Prediction: {task_name} (Input Dim={INPUT_DIM})', fontsize=14)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        save_path = os.path.join(self.save_dir, f'{task_name}_compare.png')
        plt.savefig(save_path, dpi=300)
        print(f"[Visualizer] Comparison plot saved to: {save_path}")
        plt.show()

    def plot_online_performance(self, y_true, y_pred, a_history, task_name):
        """
        移植自 RLS 的可视化函数，用于展示时域上的跟踪效果和参数变化（即使参数是固定的）
        """
        num_joints = y_true.shape[1]
        time = np.arange(len(y_true))
        
        # --- 图1: 力矩跟踪效果 ---
        fig, axes = plt.subplots(num_joints, 1, figsize=(10, 2.5 * num_joints), sharex=True)
        if num_joints == 1: axes = [axes]
        
        for i in range(num_joints):
            ax = axes[i]
            ax.plot(time, y_true[:, i], 'k-', lw=1.5, alpha=0.8, label='True Torque')
            ax.plot(time, y_pred[:, i], 'r--', lw=1.5, alpha=0.9, label='LS Prediction')
            
            # 误差统计
            rmse = np.sqrt(np.mean((y_true[:, i] - y_pred[:, i])**2))
            ax.set_title(f'Joint {i+1} - RMSE: {rmse:.4f}')
            ax.set_ylabel('Torque (Nm)')
            ax.grid(True, linestyle='--', alpha=0.5)
            if i == 0: ax.legend(loc='upper right')

        axes[-1].set_xlabel('Time Steps')
        plt.suptitle(f'Batch LS Performance on Query Set: {task_name}', fontsize=14)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(self.save_dir, f'{task_name}_tracking_online.png'), dpi=300)
        
        # --- 图2: 参数 a 的在线变化过程 (LS下为常数) ---
        plt.figure(figsize=(10, 5))
        a_hist_arr = np.array(a_history) # (T, 4)
        colors = ['r', 'g', 'b', 'orange']
        
        for i in range(num_joints):
            plt.plot(time, a_hist_arr[:, i], label=f'a_joint_{i+1}', color=colors[i], lw=1.5)
            
        plt.title(f'Evolution of Adapted Parameters (a) over Time\n(Batch LS = Static Parameters)')
        plt.xlabel('Time Steps')
        plt.ylabel('Parameter Value')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{task_name}_params_evolution.png'), dpi=300)
        print(f"[Visualizer] Online performance plots saved to {self.save_dir}")
        plt.show()

    def plot_a_star(self, a_values, task_name="Task"):
        plt.figure(figsize=(8, 4))
        x_indices = np.arange(len(a_values))
        plt.bar(x_indices, a_values, color='skyblue', edgecolor='black')
        plt.xlabel('Dimension Index')
        plt.ylabel('Parameter Value (a)')
        plt.title(f'Adapted Task Parameters (a) for {task_name}')
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.savefig(os.path.join(self.save_dir, f'{task_name}_params.png'))
        plt.show()

# ================= 3. 数据处理 (关键修改点) =================

def load_and_process_mat(file_path):
    """
    加载单个 .mat 文件并处理成 20 维输入特征
    """
    try:
        mat = scipy.io.loadmat(file_path, squeeze_me=True)
        
        def get_d(key):
            if key not in mat:
                raise ValueError(f"Key '{key}' not found in mat file!")
            d = np.array(mat[key], dtype=np.float32)
            if d.ndim == 1: d = d[:, np.newaxis]
            elif d.ndim == 2 and d.shape[0] < d.shape[1]: d = d.T
            return d

        # [修改点] 确保这里提取了 P1 和 P2
        q = get_d('q')
        q_dot = get_d('q_dot')
        mcg = get_d('MCG')
        p1 = get_d('P1')
        p2 = get_d('P2')
        tau = get_d('tau_load')

        # [修改点] 拼接顺序必须与训练时完全一致！
        # 4+4+4+4+4 = 20 维
        X = np.column_stack((q, q_dot, mcg, p1, p2))
        Y = tau
        
        if X.shape[1] != INPUT_DIM:
            print(f"[Warning] Expected input dim {INPUT_DIM}, but got {X.shape[1]}")
        
        return torch.from_numpy(X), torch.from_numpy(Y)
    
    except Exception as e:
        print(f"[Error] Failed to load {file_path}: {e}")
        return None, None

# ================= 4. 推理逻辑 =================

def run_inference(test_file, model_path="model/model_meta.pth", stats_path="model/normalization_stats.pth"):
    print(f"--- Running Inference on {os.path.basename(test_file)} ---")
    
    if not os.path.exists(stats_path):
        print("Error: Normalization stats not found. Please train first.")
        return
    
    # 1. 加载归一化参数
    # 注意：如果之前是用 12 维数据训练生成的 stats，这里加载会报错或维度不匹配
    # 你必须用 INPUT_DIM=20 重新运行一遍训练脚本，生成新的 normalization_stats.pth
    stats = torch.load(stats_path, map_location=DEVICE, weights_only=False)
    X_mean, X_std = stats['X_mean'].to(DEVICE), stats['X_std'].to(DEVICE)
    Y_mean, Y_std = stats['Y_mean'].to(DEVICE), stats['Y_std'].to(DEVICE)
    
    # 2. 加载数据
    X_raw, Y_raw = load_and_process_mat(test_file)
    if X_raw is None: return
    X_raw, Y_raw = X_raw.to(DEVICE), Y_raw.to(DEVICE)
    
    # 3. 归一化
    X_norm = (X_raw - X_mean) / X_std
    Y_norm = (Y_raw - Y_mean) / Y_std
    
    # 4. 划分 Support/Query
    split_idx = int(len(X_norm) * 0.2)
    X_support = X_norm[:split_idx]
    Y_support = Y_norm[:split_idx]
    X_query = X_norm[split_idx:]
    Y_query_true_norm = Y_norm[split_idx:]
    
    # 5. 加载模型
    model = SimpleNN(input_dim=INPUT_DIM, output_dim=OUTPUT_DIM).to(DEVICE)
    try:
        model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    except RuntimeError as e:
        print(f"\n[Critical Error] Model loading failed: {e}")
        print("Reason: 权重形状不匹配。你可能修改了 INPUT_DIM 但没有重新训练模型。")
        print("Solution: 请先运行 Train_Meta_Simulink.py 重新训练模型。\n")
        return

    model.eval()
    
    with torch.no_grad():
        # Inner Loop: 计算 a
        phi_support = model(X_support)
        numerator = torch.sum(phi_support * Y_support, dim=0)
        denominator = torch.sum(phi_support ** 2, dim=0) + 1e-8
        a_task = numerator / denominator
        
        print(f"Adapted a: {a_task.cpu().numpy()}")
        
        # Outer Loop: 预测
        phi_query = model(X_query)
        Y_pred_norm = phi_query * a_task
        
        # 反归一化
        Y_pred_final = (Y_pred_norm * Y_std) + Y_mean
        Y_true_final = (Y_query_true_norm * Y_std) + Y_mean
        
    # 6. 绘图
    viz = Visualizer()
    task_name = os.path.basename(test_file).replace('.mat', '')
    viz.plot_comparison(Y_true_final.cpu().numpy(), Y_pred_final.cpu().numpy(), task_name)
    viz.plot_a_star(a_task.cpu().numpy(), task_name)
    
    
    n_steps = len(Y_true_final)
    a_val = a_task.cpu().numpy()
    a_history = np.tile(a_val, (n_steps, 1)) # (T, 4)
    
    viz.plot_online_performance(
        Y_true_final.cpu().numpy(),
        Y_pred_final.cpu().numpy(), 
        a_history, 
        task_name
    )

if __name__ == "__main__":
    # 指定测试文件
    TEST_FILE_PATH = './simulink_data/test_task_02.mat' 
    
    if not os.path.exists(TEST_FILE_PATH):
        files = glob.glob('./simulink_data/test_data/*.mat')
        if files:
            TEST_FILE_PATH = files[0]
            print(f"Using found file: {TEST_FILE_PATH}")
    
    if os.path.exists(TEST_FILE_PATH):
        run_inference(TEST_FILE_PATH)
    else:
        print("No test file found.")