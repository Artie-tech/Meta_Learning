import os
import glob
import scipy.io
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.nn.utils import spectral_norm # 必须导入，否则无法加载带 SN 的模型

# ================= 配置区域 =================
INPUT_DIM = 20   # 20维特征 (q, q_dot, mcg, p1, p2)
OUTPUT_DIM = 4   # 4个关节
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# RLS 超参数
RLS_FORGETTING_FACTOR = 0.98  # 遗忘因子 (0.95~0.999)。越小适应越快，但噪声越大。
RLS_INITIAL_COVARIANCE = 1000.0 # 初始协方差 P0。越大初始收敛越快。

# ================= 1. 模型定义 (需与 Train_Meta_Simulink.py 完全一致) =================

class SimpleNN(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, output_dim=OUTPUT_DIM):
        super(SimpleNN, self).__init__()
        # 包含了 Spectral Normalization
        self.fc1 = spectral_norm(nn.Linear(input_dim, 64))
        self.fc2 = spectral_norm(nn.Linear(64, 32))
        self.fc3 = spectral_norm(nn.Linear(32, output_dim))

    def forward(self, x):
        x = x.view(x.shape[0], -1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)

# ================= 2. RLS 在线自适应算法类 =================

class OnlineRLS:
    """
    针对 element-wise scaling 模型 (y = phi * a) 的多维独立 RLS 估计器
    """
    def __init__(self, num_dims, lambda_factor=0.99, init_P=1000.0):
        self.num_dims = num_dims
        self.lam = lambda_factor
        
        # 参数 a 初始化 (假设初始为1，或者可以设为0)
        # shape: (num_dims,)
        self.theta = np.ones(num_dims, dtype=np.float32) 
        
        # 协方差矩阵 P (这里因为是 element-wise 独立，所以每个维度维护一个标量 P 即可)
        # 如果 a 是全矩阵，这里需要是矩阵。但你的模型是 y_i = phi_i * a_i
        # shape: (num_dims,)
        self.P = np.full(num_dims, init_P, dtype=np.float32)

    def update(self, phi, y_true):
        """
        单步 RLS 更新
        phi: (num_dims,) 当前时刻特征
        y_true: (num_dims,) 当前时刻真实标签
        """
        # 避免除零
        phi = np.array(phi)
        y_true = np.array(y_true)
        
        for i in range(self.num_dims):
            # 1. 计算增益 Gain
            # k = (P * phi) / (lambda + phi^2 * P)
            # 这里的 phi[i] 是标量
            phi_val = phi[i]
            p_val = self.P[i]
            
            # 分母
            denom = self.lam + (phi_val**2) * p_val
            gain = (p_val * phi_val) / (denom + 1e-10)
            
            # 2. 计算预测误差 (a priori error)
            pred = phi_val * self.theta[i]
            error = y_true[i] - pred
            
            # 3. 更新参数 theta (即 a)
            self.theta[i] = self.theta[i] + gain * error
            
            # 4. 更新协方差 P
            # P_new = (P - gain * phi * P) / lambda
            self.P[i] = (p_val - gain * phi_val * p_val) / self.lam
            
        return self.theta

    def predict(self, phi):
        return phi * self.theta

# ================= 3. 可视化类 =================

class Visualizer:
    def __init__(self, save_dir='figure/rls_results'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans'] 
        plt.rcParams['axes.unicode_minus'] = False

    def plot_online_performance(self, y_true, y_pred, a_history, task_name):
        num_joints = y_true.shape[1]
        time = np.arange(len(y_true))
        
        # --- 图1: 力矩跟踪效果 ---
        fig, axes = plt.subplots(num_joints, 1, figsize=(10, 2.5 * num_joints), sharex=True)
        if num_joints == 1: axes = [axes]
        
        for i in range(num_joints):
            ax = axes[i]
            ax.plot(time, y_true[:, i], 'k-', lw=1.5, alpha=0.8, label='True Torque')
            ax.plot(time, y_pred[:, i], 'r--', lw=1.5, alpha=0.9, label='RLS Adaptive Pred')
            
            # 误差统计
            rmse = np.sqrt(np.mean((y_true[:, i] - y_pred[:, i])**2))
            ax.set_title(f'Joint {i+1} - RMSE: {rmse:.4f}')
            ax.set_ylabel('Torque (Nm)')
            ax.grid(True, linestyle='--', alpha=0.5)
            if i == 0: ax.legend(loc='upper right')

        axes[-1].set_xlabel('Time Steps')
        plt.suptitle(f'Online RLS Adaptation: {task_name}', fontsize=14)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(self.save_dir, f'{task_name}_tracking.png'), dpi=300)
        
        # --- 图2: 参数 a 的在线变化过程 ---
        plt.figure(figsize=(10, 5))
        a_hist_arr = np.array(a_history) # (T, 4)
        colors = ['r', 'g', 'b', 'orange']
        
        for i in range(num_joints):
            plt.plot(time, a_hist_arr[:, i], label=f'a_joint_{i+1}', color=colors[i], lw=1.5)
            
        plt.title(f'Evolution of Adaptive Parameters (a) over Time\n(Forgetting Factor={RLS_FORGETTING_FACTOR})')
        plt.xlabel('Time Steps')
        plt.ylabel('Parameter Value')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{task_name}_params_evolution.png'), dpi=300)
        print(f"Plots saved to {self.save_dir}")
        plt.show()

# ================= 4. 数据处理 =================

def load_mat_data(file_path):
    try:
        mat = scipy.io.loadmat(file_path, squeeze_me=True)
        def get_d(key):
            if key not in mat: raise ValueError(f"Missing {key}")
            d = np.array(mat[key], dtype=np.float32)
            if d.ndim == 1: d = d[:, np.newaxis]
            elif d.ndim == 2 and d.shape[0] < d.shape[1]: d = d.T
            return d

        # 必须与训练时的 20 维顺序完全一致
        X = np.column_stack((get_d('q'), get_d('q_dot'), get_d('MCG'), get_d('P1'), get_d('P2')))
        Y = get_d('tau_load')
        return torch.from_numpy(X), torch.from_numpy(Y)
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None

# ================= 5. 主推理逻辑 (Online RLS Loop) =================

def run_online_inference(test_file, model_path="model/model_meta.pth", stats_path="model/normalization_stats.pth"):
    print(f"\n=== Running Online RLS Inference on {os.path.basename(test_file)} ===")
    
    # 1. 加载归一化统计量
    if not os.path.exists(stats_path):
        print("Stats file not found. Train model first.")
        return
    stats = torch.load(stats_path, map_location=DEVICE)
    X_mean, X_std = stats['X_mean'].to(DEVICE), stats['X_std'].to(DEVICE)
    Y_mean, Y_std = stats['Y_mean'].to(DEVICE), stats['Y_std'].to(DEVICE)

    # 2. 加载数据
    X_raw, Y_raw = load_mat_data(test_file)
    if X_raw is None: return
    
    # 3. 归一化 (注意：RLS 是在归一化空间进行的)
    X_norm = (X_raw.to(DEVICE) - X_mean) / X_std
    Y_norm_true = (Y_raw.to(DEVICE) - Y_mean) / Y_std
    
    # 4. 加载模型
    model = SimpleNN().to(DEVICE)
    try:
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    except Exception as e:
        print(f"Model load failed: {e}\nCheck INPUT_DIM match.")
        return
    model.eval()

    # 5. RLS 初始化
    rls = OnlineRLS(num_dims=OUTPUT_DIM, 
                    lambda_factor=RLS_FORGETTING_FACTOR, 
                    init_P=RLS_INITIAL_COVARIANCE)
    
    # 记录器
    y_preds_history = []
    a_history = []
    
    # 转为 numpy 以便逐点处理 (模拟实时循环)
    X_stream = X_norm.cpu().numpy()
    Y_stream = Y_norm_true.cpu().numpy()
    
    print(f"Starting online loop for {len(X_stream)} steps...")
    
    # --- 6. 实时在线循环 (Online Loop) ---
    with torch.no_grad():
        for t in range(len(X_stream)):
            # A. 传感器数据进来，模型前向传播提取特征 Phi
            x_t_tensor = torch.tensor(X_stream[t:t+1], device=DEVICE) # (1, 20)
            phi_t_tensor = model(x_t_tensor) # (1, 4)
            phi_t = phi_t_tensor.cpu().numpy().flatten() # (4,)
            
            # B. 使用当前的 a 预测 (Pre-update prediction)
            # y_hat = phi * a_old
            y_pred_t_norm = rls.predict(phi_t)
            
            # C. 获取真实标签 (反馈)
            y_true_t_norm = Y_stream[t]
            
            # D. RLS 更新参数 a
            current_a = rls.update(phi=phi_t, y_true=y_true_t_norm)
            
            # E. 记录结果
            # 为了更好的可视化，我们记录的是更新后的 a 和预测值
            # 实际控制中，通常使用 Pre-update prediction 作为输出
            
            # 反归一化保存，以便看物理量
            y_pred_phys = (y_pred_t_norm * Y_std.cpu().numpy()) + Y_mean.cpu().numpy()
            y_preds_history.append(y_pred_phys)
            a_history.append(current_a.copy()) # 必须 copy
            
    # 7. 汇总与可视化
    y_preds_arr = np.array(y_preds_history)
    Y_true_phys = Y_raw.numpy() # 原始物理真值
    
    viz = Visualizer()
    task_name = os.path.basename(test_file).replace('.mat', '')
    viz.plot_online_performance(Y_true_phys, y_preds_arr, a_history, task_name)

if __name__ == "__main__":
    # 自动寻找测试文件
    files = glob.glob('./simulink_data/test_data/*.mat')
    if files:
        TEST_FILE = files[1] # 默认取第一个
        # 如果你想指定特定的测试文件：
        # TEST_FILE = './simulink_data/test_case_heavy_load.mat'
        run_online_inference(TEST_FILE)
    else:
        print("No .mat files found in ./simulink_data")