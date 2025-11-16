# --- [BAGIAN 1] IMPORT SEMUA LIBRARY ---
# Membersihkan impor ganda dan mengumpulkan di satu tempat
import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 

# ---------------------------------------------------------------------

# --- [LANGKAH 1] PERSIAPAN LINGKUNGAN (ENVIRONMENT) ---
# (Class MinimarketEnv Anda, tidak ada perubahan)

class MinimarketEnv:
    """
    Class Lingkungan (Environment) kustom untuk simulasi
    Kontrol Stok Minuman Kemasan di Minimarket Kecil.
    """
    
    def __init__(self):
        # 4 (Stok) x 2 (Hari) x 2 (Promo)
        self.n_states = 16
        # 0: Tidak Pesan, 1: Pesan Sedikit, 2: Pesan Banyak
        self.n_actions = 3
        self.max_days = 30 # Batas episode
        
        self.stok_level_to_units = {
            0: 0,  # Kosong
            1: 2,  # Rendah
            2: 5,  # Sedang
            3: 8   # Tinggi
        }
        
        self.current_day = 0
        self.current_state_idx = 0

    def _encode_state(self, level_stok, tipe_hari, status_promo):
        """Mengubah 3 fitur state menjadi satu indeks state (0-15)."""
        return (level_stok * 4) + (tipe_hari * 2) + status_promo

    def _decode_state(self, state_idx):
        """Mengubah satu indeks state (0-15) kembali ke 3 fitur."""
        level_stok = state_idx // 4
        tipe_hari = (state_idx % 4) // 2
        status_promo = state_idx % 2
        return level_stok, tipe_hari, status_promo

    def _get_demand(self, tipe_hari, status_promo):
        """Menghasilkan permintaan (demand) acak."""
        if tipe_hari == 0 and status_promo == 0: # Weekday, No Promo
            return np.random.randint(0, 3) # 0, 1, atau 2
        elif tipe_hari == 0 and status_promo == 1: # Weekday, Promo
            return np.random.randint(2, 5) # 2, 3, atau 4
        elif tipe_hari == 1 and status_promo == 0: # Weekend, No Promo
            return np.random.randint(2, 5) # 2, 3, atau 4
        else: # Weekend, Promo
            return np.random.randint(4, 8) # 4, 5, 6, atau 7

    def _get_new_stok_level(self, units):
        """Memetakan sisa unit kembali ke kategori Level Stok (0-3)."""
        if units == 0: return 0 # Kosong
        elif units <= 2: return 1 # Rendah
        elif units <= 5: return 2 # Sedang
        else: return 3 # Tinggi

    def reset(self):
        """Reset lingkungan ke kondisi awal (Hari ke-0)."""
        self.current_day = 0
        start_stok, start_hari, start_promo = 1, 0, 0
        self.current_state_idx = self._encode_state(start_stok, start_hari, start_promo)
        return self.current_state_idx

    def step(self, action):
        """
        Fungsi utama: Menerima 'action' dan mengembalikan 
        'new_state', 'reward', 'done'.
        """
        
        if action not in [0, 1, 2]:
            raise ValueError(f"Aksi tidak valid: {action}.")
            
        level_stok, tipe_hari, status_promo = self._decode_state(self.current_state_idx)
        
        # 3. Terapkan Aksi (Stok Datang)
        stok_unit_saat_ini = self.stok_level_to_units[level_stok]
        if action == 1 and level_stok < 2: # Pesan Sedikit
            stok_unit_saat_ini = self.stok_level_to_units[2]
        elif action == 2: # Pesan Banyak
            stok_unit_saat_ini = self.stok_level_to_units[3]

        # 4. Simulasi Permintaan (Demand)
        permintaan = self._get_demand(tipe_hari, status_promo)
        
        # 5. Hitung Reward dan Stok Akhir
        total_reward = 0
        if permintaan > stok_unit_saat_ini:
            unit_terjual = stok_unit_saat_ini
            stok_akhir_unit = 0
            total_reward += -10 # Hukuman stockout
        else:
            unit_terjual = permintaan
            stok_akhir_unit = stok_unit_saat_ini - unit_terjual
            
        total_reward += (unit_terjual * 5) # Reward penjualan
        
        stok_akhir_level = self._get_new_stok_level(stok_akhir_unit)
        
        if stok_akhir_level == 2: # Hukuman Biaya Simpan
            total_reward += -2
        
        if stok_akhir_unit > 0 and np.random.rand() < 0.1: # Hukuman Kadaluwarsa
            stok_akhir_unit = max(0, stok_akhir_unit - 1)
            total_reward += -5
                
        # 6. Tentukan State Hari Berikutnya (new_state)
        new_level_stok = self._get_new_stok_level(stok_akhir_unit)
        self.current_day += 1
        new_tipe_hari = 0 if (self.current_day % 7 < 5) else 1
        new_status_promo = 1 if np.random.rand() < 0.3 else 0
        
        new_state_idx = self._encode_state(new_level_stok, new_tipe_hari, new_status_promo)
        self.current_state_idx = new_state_idx
        
        done = (self.current_day == self.max_days)
        
        return new_state_idx, total_reward, done

# ---------------------------------------------------------------------

# --- [BAGIAN 2] FUNGSI HELPER UNTUK PELATIHAN (Refaktor dari Langkah 2 & 3) ---
# (Ini diperlukan agar kita bisa melatih model beberapa kali untuk Langkah 5)

def train_q_learning(env, total_episodes, learning_rate, discount_factor, max_epsilon, min_epsilon, decay_rate):
    """
    FungSI INI MENGGABUNGKAN LANGKAH 2 (PELATIHAN).
    Melatih agen Q-Learning dan mengembalikan riwayat reward + Q-Table.
    """
    
    q_table = np.zeros((env.n_states, env.n_actions))
    rewards_all_episodes = []
    epsilon = max_epsilon
    
    for episode in range(total_episodes):
        state = env.reset()
        done = False
        total_reward_episode = 0
        
        for day in range(env.max_days):
            # A. Pilih Aksi (Epsilon-Greedy)
            exploration_rate_threshold = np.random.uniform(0, 1)
            if exploration_rate_threshold < epsilon:
                action = np.random.choice(env.n_actions) # Eksplorasi
            else:
                action = np.argmax(q_table[state, :]) # Eksploitasi

            # B. Lakukan Aksi
            new_state, reward, done = env.step(action)

            # C. Perbarui Q-Table (Persamaan Bellman)
            old_q_value = q_table[state, action]
            max_future_q = np.max(q_table[new_state, :])
            new_q_value = (1 - learning_rate) * old_q_value + \
                          learning_rate * (reward + discount_factor * max_future_q)
            q_table[state, action] = new_q_value

            state = new_state
            total_reward_episode += reward
            if done: break
        
        # E. Penurunan Epsilon
        epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
        
        # F. Simpan Total Reward
        rewards_all_episodes.append(total_reward_episode)
        
        if (episode + 1) % 2000 == 0:
            print(f"  (Training Gamma={discount_factor}): Episode {episode + 1}/{total_episodes} selesai.")
            
    return rewards_all_episodes, q_table

def calculate_moving_average(rewards, window_size=100):
    """Fungsi helper untuk menghaluskan kurva reward."""
    return pd.Series(rewards).rolling(window=window_size).mean()

# ---------------------------------------------------------------------

# --- [BAGIAN 3] EKSEKUSI UTAMA (Menjalankan semua 5 Langkah) ---

# Inisialisasi Lingkungan
env = MinimarketEnv()

# Definisikan Hiperparameter Utama (Default)
TOTAL_EPISODES = 10000
LEARNING_RATE = 0.8
GAMMA_TINGGI = 0.9  # Gamma "Visioner" (untuk pelatihan utama)
MAX_EPSILON = 1.0
MIN_EPSILON = 0.01
DECAY_RATE = 0.005
WINDOW_SIZE = 100

# --- [LANGKAH 2] PELATIHAN UTAMA ---
print("--- [LANGKAH 2] MEMULAI PELATIHAN UTAMA (Gamma = 0.9) ---")
# Kita latih model utama dengan Gamma tinggi
rewards_main, q_table_main = train_q_learning(
    env, TOTAL_EPISODES, LEARNING_RATE, GAMMA_TINGGI, 
    MAX_EPSILON, MIN_EPSILON, DECAY_RATE
)
print("--- PELATIHAN UTAMA SELESAI ---")


# --- [LANGKAH 3] ANALISIS KONVERGENSI (dari Pelatihan Utama) ---
print("\n--- [LANGKAH 3] ANALISIS KONVERGENSI (Pelatihan Utama) ---")
# Hitung MA dari hasil pelatihan utama
ma_gamma_tinggi = calculate_moving_average(rewards_main, WINDOW_SIZE)

plt.figure(figsize=(12, 6))
plt.plot(ma_gamma_tinggi, color='green')
plt.title(f'Kurva Pembelajaran (Gamma={GAMMA_TINGGI}, Window={WINDOW_SIZE})')
plt.xlabel('Episode')
plt.ylabel('Rata-Rata Reward (Moving Average)')
plt.grid(True)
plt.show()


# --- [LANGKAH 4] ANALISIS KEBIJAKAN (dari Pelatihan Utama) ---
print("\n--- [LANGKAH 4] ANALISIS KEBIJAKAN (POLICY) ---")
# Gunakan q_table_main dari pelatihan utama untuk dianalisis
optimal_policy_indices = np.argmax(q_table_main, axis=1)

action_map = {
    0: "Tdk Pesan",
    1: "Pesan Dikit",
    2: "Pesan Banyak"
}
optimal_policy_labels = [action_map[i] for i in optimal_policy_indices]

policy_grid = optimal_policy_indices.reshape((4, 2, 2))
policy_labels_grid = np.array(optimal_policy_labels).reshape((4, 2, 2))

stok_labels = ['0: Kosong', '1: Rendah', '2: Sedang', '3: Tinggi']
hari_labels = ['0: Weekday', '1: Weekend']

fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
fig.suptitle('Kebijakan Optimal (Policy) yang Dipelajari Agen', fontsize=16)

# Plot 1: Kondisi "Tidak Promo" (Promo = 0)
sns.heatmap(policy_grid[:, :, 0], 
            ax=axes[0], 
            annot=policy_labels_grid[:, :, 0], fmt="",
            cmap="viridis", linewidths=.5,
            cbar_kws={'label': 'Indeks Aksi (0, 1, 2)'})
axes[0].set_title('Kondisi: TIDAK PROMO (Promo = 0)')
axes[0].set_xticklabels(hari_labels)
axes[0].set_yticklabels(stok_labels)
axes[0].set_xlabel('Tipe Hari')
axes[0].set_ylabel('Level Stok')

# Plot 2: Kondisi "Sedang Promo" (Promo = 1)
sns.heatmap(policy_grid[:, :, 1], 
            ax=axes[1], 
            annot=policy_labels_grid[:, :, 1], fmt="",
            cmap="viridis", linewidths=.5,
            cbar_kws={'label': 'Indeks Aksi (0, 1, 2)'})
axes[1].set_title('Kondisi: SEDANG PROMO (Promo = 1)')
axes[1].set_xticklabels(hari_labels)
axes[1].set_xlabel('Tipe Hari')
axes[1].set_ylabel('')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()


# --- [LANGKAH 5] EKSPERIMEN HIPERPARAMETER (YANG HILANG) ---
print("\n--- [LANGKAH 5] EKSPERIMEN HIPERPARAMETER (Gamma) ---")

# Tentukan parameter untuk model "Miopik"
GAMMA_RENDAH = 0.1 

print(f"--- Melatih Model Eksperimen: Gamma = {GAMMA_RENDAH} ---")
# Latih model KEDUA dengan Gamma rendah
# Kita tidak perlu menyimpan q_table-nya, hanya riwayat reward
rewards_eksperimen, _ = train_q_learning(
    env, TOTAL_EPISODES, LEARNING_RATE, GAMMA_RENDAH, 
    MAX_EPSILON, MIN_EPSILON, DECAY_RATE
)
print("--- Pelatihan Eksperimen Selesai ---")

# Hitung MA untuk model eksperimen
ma_gamma_rendah = calculate_moving_average(rewards_eksperimen, WINDOW_SIZE)

# Buat Plot Perbandingan
print("--- Menampilkan Plot Perbandingan (Langkah 5) ---")
plt.figure(figsize=(12, 7))

# Plot 1 (dari Langkah 3)
plt.plot(ma_gamma_tinggi, label=f'Gamma = {GAMMA_TINGGI} (Visioner / Jangka Panjang)')
# Plot 2 (dari Langkah 5)
plt.plot(ma_gamma_rendah, label=f'Gamma = {GAMMA_RENDAH} (Miopik / Jangka Pendek)')

plt.title('Perbandingan Kurva Pembelajaran: Dampak Gamma (Discount Factor)')
plt.xlabel('Episode')
plt.ylabel(f'Rata-Rata Reward (Moving Average Window={WINDOW_SIZE})')
plt.legend()
plt.grid(True)
plt.show()

print("\n--- SEMUA 5 LANGKAH TA-07 SELESAI ---")