import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import os

OUTPUT_DIM = 4

# ================= 1. Model Definitions (Must match Train_DAIML_Strict) =================

class PhiNetwork(nn.Module):
    def __init__(self, input_dim=12, hidden_dim=64, output_dim=6):
        super(PhiNetwork, self).__init__()
        # Matches mlmodel.py architecture
        self.fc1 = nn.Linear(input_dim, 50)
        self.fc2 = nn.Linear(50, 60)
        self.fc3 = nn.Linear(60, 50)
        self.fc4 = nn.Linear(50, output_dim - 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        
        # Concat 1s
        if x.dim() == 1:
            bias = torch.ones(1, device=x.device)
            return torch.cat([x, bias], dim=0)
        else:
            bias = torch.ones((x.shape[0], 1), device=x.device)
            return torch.cat([x, bias], dim=-1)


class MetaSimpleNN(nn.Module):
    def __init__(self, input_dim=12, output_dim=4):
        super(MetaSimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, output_dim)

    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

# ================= 2. Loading & Processing =================

def load_single_test_file(file_path):
    print(f"Loading test file: {file_path}")
    mat_contents = scipy.io.loadmat(file_path, squeeze_me=True)
    
    def get_data(key):
        d = mat_contents[key]
        if d.ndim == 2 and d.shape[0] < d.shape[1]: d = d.T
        if d.ndim == 1: d = d[:, np.newaxis]
        return d.astype(np.float32)

    q = get_data('q')
    q_dot = get_data('q_dot')
    mcg = get_data('MCG')
    p1 = get_data('P1') 
    p2 = get_data('P2')
    tau_load = get_data('tau_load') 
    t = get_data('t')

    # Ensure lengths match
    min_len = min(len(q), len(q_dot), len(mcg), len(tau_load), len(t), len(p1), len(p2))
    X = np.column_stack((q[:min_len], q_dot[:min_len], mcg[:min_len], p1[:min_len], p2[:min_len]))
    Y = tau_load[:min_len]
    t = t[:min_len]
    return torch.from_numpy(X), torch.from_numpy(Y), t

def run_neural_fly_test(model_path, stats_path, test_file, adaptation_duration=1.0):
    """
    adaptation_duration: Time in seconds to use for adaptation (Support Set)
    """
    device = torch.device("cpu")
    
    # 1. Load Stats
    if os.path.exists(stats_path):
        stats = torch.load(stats_path)
        X_mean = stats['X_mean'].to(device)
        X_std = stats['X_std'].to(device)
        Y_mean = stats['Y_mean'].to(device)
        Y_std = stats['Y_std'].to(device)
    else:
        print("Stats not found! Using identity.")
        X_mean, X_std, Y_mean, Y_std = 0, 1, 0, 1

    # 2. Load Data
    X_raw, Y_raw, t_vector = load_single_test_file(test_file)
    X_norm = (X_raw - X_mean) / X_std
    # Neural-Fly adapts to raw or normalized? 
    # The 'a' maps Phi(X_norm) -> Y_norm usually.
    Y_norm = (Y_raw - Y_mean) / Y_std
    
    # 3. Split by Time (Online Adaptation Scenario)
    # Support: t < adaptation_duration
    # Query: t >= adaptation_duration
    # t_vector is [N, 1], so we flatten the mask to [N] for row indexing
    mask_support = (t_vector < adaptation_duration).reshape(-1)
    mask_query = ~mask_support
    
    if np.sum(mask_support) < 10:
        print("Warning: Adaptation duration too short, taking first 100 samples.")
        mask_support[:100] = True
        mask_query[:] = True
        mask_query[:100] = False
    
    mask_support = mask_support.astype(bool)
    mask_query = mask_query.astype(bool)
    mask_support_tensor = torch.from_numpy(mask_support).to(torch.bool)
    mask_query_tensor = torch.from_numpy(mask_query).to(torch.bool)

    X_support = X_norm[mask_support_tensor]
    Y_support = Y_norm[mask_support_tensor]
    X_query = X_norm[mask_query_tensor]
    
    # 4. Load Model
    checkpoint = torch.load(model_path, map_location=device)
    latent_dim = checkpoint.get('latent_dim', 6)
    gamma = checkpoint.get('gamma', 10.0)
    
    phi_net = PhiNetwork(input_dim=12, output_dim=latent_dim).to(device)
    phi_net.load_state_dict(checkpoint['phi_state'])
    phi_net.eval()
    
    # 5. Closed-Form Adaptation on Support Set
    print(f"Adapting on {len(X_support)} samples ({adaptation_duration}s)...")
    
    # Check dimensions
    expected_dim = phi_net.fc1.in_features
    if X_support.shape[1] > expected_dim:
        print(f"Note: Adjusting input from {X_support.shape[1]} to {expected_dim} features for this model.")
        X_support_in = X_support[:, :expected_dim]
    else:
        X_support_in = X_support

    with torch.no_grad():
        Phi_support = phi_net(X_support_in) # [K, dim_a]
        Phi_T = Phi_support.transpose(0, 1)
        
        # Least Squares: a = (Phi^T Phi + eps*I)^-1 Phi^T Y
        reg_eye = torch.eye(latent_dim) * 1e-4
        Phi_sq = torch.mm(Phi_T, Phi_support)
        A_inv = torch.inverse(Phi_sq + reg_eye)
        
        a_matrix = torch.mm(torch.mm(A_inv, Phi_T), Y_support)
        
        # Normalization
        norm_a = torch.norm(a_matrix, p='fro')
        if norm_a > gamma:
            a_matrix = a_matrix / norm_a * gamma
            print(f"Adaptation 'a' clipped (Norm: {norm_a:.2f} -> {gamma})")
        else:
            print(f"Adaptation 'a' Norm: {norm_a:.2f}")

    # 6. Prediction on Query Set
    with torch.no_grad():
        # Nominal (Mean) Prediction: a = 0 ??? 
        # Or just Pre-trained phi with Average 'a' from training? 
        # Usually Baseline is 'No Adaptation', i.e., avg expectation. 
        # But here we show 'Adapted'.
        
        if X_query.shape[1] > expected_dim:
            X_query_in = X_query[:, :expected_dim]
        else:
            X_query_in = X_query

        Phi_query = phi_net(X_query_in)
        Y_pred_norm = torch.mm(Phi_query, a_matrix)
        
        # Un-normalize
        Y_pred = Y_pred_norm * Y_std + Y_mean
        Y_true_query = Y_raw[mask_query]
        t_query = t_vector[mask_query]

    # 7. Metrics
    mse = torch.mean((Y_pred - Y_true_query)**2).item()
    rmse = np.sqrt(mse)
    print(f"Test RMSE: {rmse:.4f}")
    
    return t_query, Y_true_query.numpy(), Y_pred.numpy(), rmse

def run_meta_learning_test(model_path, stats_path, test_file, adaptation_duration=1.0, adaptation_steps=50, lr=0.01):
    device = torch.device("cpu")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Meta model not found: {model_path}")

    if os.path.exists(stats_path):
        stats = torch.load(stats_path)
        X_mean = stats['X_mean'].to(device)
        X_std = stats['X_std'].to(device)
        Y_mean = stats['Y_mean'].to(device)
        Y_std = stats['Y_std'].to(device)
    else:
        print("Stats not found! Using identity.")
        X_mean, X_std, Y_mean, Y_std = 0, 1, 0, 1

    X_raw, Y_raw, t_vector = load_single_test_file(test_file)
    X_norm = (X_raw - X_mean) / X_std
    Y_norm = (Y_raw - Y_mean) / Y_std

    mask_support = (t_vector.reshape(-1) < adaptation_duration)
    mask_query = ~mask_support
    if np.sum(mask_support) < 10:
        print("Warning: Adaptation duration too short, taking first 100 samples (meta).")
        mask_support[:100] = True
        mask_query[:] = True
        mask_query[:100] = False

    mask_support = mask_support.astype(bool)
    mask_query = mask_query.astype(bool)
    mask_support_tensor = torch.from_numpy(mask_support).to(torch.bool)
    mask_query_tensor = torch.from_numpy(mask_query).to(torch.bool)

    X_support = X_norm[mask_support_tensor]
    Y_support = Y_norm[mask_support_tensor]
    X_query = X_norm[mask_query_tensor]
    Y_query = Y_norm[mask_query_tensor]

    meta_model = MetaSimpleNN(input_dim=20, output_dim=OUTPUT_DIM).to(device)
    meta_model.load_state_dict(torch.load(model_path, map_location=device))
    meta_model.eval()

    if len(X_support) == 0:
        raise ValueError("Support set is empty for meta adaptation.")

    loss_fn = nn.MSELoss()
    a_param = torch.zeros((OUTPUT_DIM,), device=device, requires_grad=True)
    optimizer_a = torch.optim.SGD([a_param], lr=lr)

    phi_support = meta_model(X_support).detach()
    for step in range(adaptation_steps):
        optimizer_a.zero_grad()
        pred_support = phi_support * a_param
        loss_support = loss_fn(pred_support, Y_support)
        loss_support.backward()
        optimizer_a.step()

    a_final = a_param.detach()

    with torch.no_grad():
        Phi_query = meta_model(X_query)
        Y_pred_norm = Phi_query * a_final
        Y_pred = Y_pred_norm * Y_std + Y_mean
        Y_true_query = Y_raw[mask_query]
        t_query = t_vector[mask_query]

    mse = torch.mean((Y_pred - Y_true_query)**2).item()
    rmse = np.sqrt(mse)
    print(f"Meta-Learning Test RMSE: {rmse:.4f}")

    return t_query, Y_true_query.numpy(), Y_pred.numpy(), rmse

def plot_results(t, y_true, y_pred, title="Neural-Fly Prediction", filename='test_result_daiml_strict.png', gt_style='k-', pred_style='r--'):
    plt.figure(figsize=(10, 5))
    plt.plot(t, y_true[:, 0], gt_style, alpha=0.6, label='Ground Truth')
    plt.plot(t, y_pred[:, 0], pred_style, alpha=0.8, label='Adapted Pred')
    plt.title(f"{title} - Joint 1")
    plt.xlabel("Time (s)")
    plt.ylabel("Torque")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

if __name__ == "__main__":
    MODEL_PATH = "model/model_daiml_strict.pth"
    META_MODEL_PATH = "model/model_meta.pth"
    STATS_PATH = "model/normalization_stats_strict.pth"
    if not os.path.exists(STATS_PATH):
        STATS_PATH = "model/normalization_stats_strict.pth"

    DATA_DIR = "./simulink_data"

    files = [f for f in os.listdir(DATA_DIR) if f.endswith(".mat")]

    if not files:
        print("No MAT files found for testing.")
        raise SystemExit(0)

    test_file = os.path.join(DATA_DIR, files[0])

    if os.path.exists(MODEL_PATH):
        t, y_true, y_pred, rmse = run_neural_fly_test(MODEL_PATH, STATS_PATH, test_file, adaptation_duration=1.0)
        plot_results(t, y_true, y_pred, title="DAIML Strict Prediction", filename='test_result_daiml_strict.png')
        print(f"DAIML Strict RMSE: {rmse:.4f}")
    else:
        print(f"DAIML model not found at {MODEL_PATH}.")

    if os.path.exists(META_MODEL_PATH):
        t_meta, y_meta_true, y_meta_pred, meta_rmse = run_meta_learning_test(
            META_MODEL_PATH, STATS_PATH, test_file, adaptation_duration=1.0, adaptation_steps=50, lr=0.01)
        plot_results(t_meta, y_meta_true, y_meta_pred, title="Meta-Learning Prediction",
                     filename='test_result_meta_learning.png', pred_style='g--')
        print(f"Meta-Learning RMSE: {meta_rmse:.4f}")
    else:
        print(f"Meta model not found at {META_MODEL_PATH}.")
