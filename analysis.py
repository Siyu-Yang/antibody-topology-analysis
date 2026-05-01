import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from math import pi

# --- 1. 数据加载与预处理 ---
# def load_and_normalize(label):
#     df = pd.read_csv(f"master_gfv_{label}.csv")
#     # 将字符串形式的列表转换为 numpy array
#     if isinstance(df['gfv_vector'].iloc[0], str):
#         df['gfv_vector'] = df['gfv_vector'].apply(lambda x: np.fromstring(x.strip("[]"), sep=','))
    
#     # 提取矩阵 (N_samples x 15_orbits)
#     counts = np.stack(df['gfv_vector'].values)
    
#     # 计算 Relative GFV (归一化)
#     # 增加 1e-9 防止除零
#     rel_gfv = counts / (counts.sum(axis=1, keepdims=True) + 1e-9)
    
#     # 计算 Log-scale GFV (用于雷达图)
#     log_gfv = np.log10(counts + 1)
    
#     return rel_gfv, log_gfv, df['pdb_id'].values
def load_and_normalize(label):
    df = pd.read_csv(f"master_gfv_{label}.csv")
    if isinstance(df['gfv_vector'].iloc[0], str):
        df['gfv_vector'] = df['gfv_vector'].apply(lambda x: np.fromstring(x.strip("[]"), sep=','))
    
    counts = np.stack(df['gfv_vector'].values)
    
    # 1. 相对频率 (用于 1.91x 统计)
    rel_gfv = counts / (counts.sum(axis=1, keepdims=True) + 1e-9)
    
    # 2. 修改：绘图专用数据 (对相对频率取对数)
    # 使用 1e-5 作为底数，这样 log 后的值通常在 -5 到 0 之间
    # 为了雷达图好看，我们可以整体加上一个偏移量（例如 5），让值变成正数
    plot_gfv = np.log10(rel_gfv + 1e-5) + 5 
    
    return rel_gfv, plot_gfv, df['pdb_id'].values


# 加载五个数据集
groups = ['fr_global', 'cdr_global', 'cdrh3_with_context', 'cdr_local_background', 'cdrh3_no_context']
data_rel = {}
data_log = {}
pdbs = {}

for g in groups:
    data_rel[g], data_log[g], pdbs[g] = load_and_normalize(g)

# --- 2. 统计检验工具函数 ---
def compute_stats(data1, data2):
    results = []
    for i in range(15):
        # Mann-Whitney U 检验
        stat, p = mannwhitneyu(data1[:, i], data2[:, i], alternative='two-sided')
        # Cohen's d 效应量
        mean_diff = np.mean(data1[:, i]) - np.mean(data2[:, i])
        pooled_std = np.sqrt((np.var(data1[:, i]) + np.var(data2[:, i])) / 2) + 1e-9
        d = mean_diff / pooled_std
        results.append({'Orbit': f'O{i}', 'p_value': p, 'cohen_d': d})
    return pd.DataFrame(results)

# --- 3. 绘图函数：雷达图 ---
# def plot_radar(data_dict, title, filename):
#     categories = [f'O{i}' for i in range(15)]
#     N = len(categories)
#     angles = [n / float(N) * 2 * pi for n in range(N)]
#     angles += angles[:1]
    
#     fig, ax = plt.subplots(figsize=(15, 10), subplot_kw=dict(polar=True))
    
#     for label, vectors in data_dict.items():
#         values = np.mean(vectors, axis=0).tolist()
#         values += values[:1]
#         ax.plot(angles, values, linewidth=2, label=label)
#         ax.fill(angles, values, alpha=0.1)

#     ax.set_xticks(angles[:-1])
#     ax.set_xticklabels(categories)
#     plt.title(title, size=15)
#     plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
#     plt.savefig(filename, dpi=300)
#     plt.close()

def plot_radar(data_dict, title, filename):
    categories = [f'O{i}' for i in range(15)]
    N = len(categories)
    
    # 计算角度
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]
    
    # 1. 调整画布大小：改为正方形 (10x10) 比例更协调
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    # 调整极坐标图的起始角度
    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)

    for label, vectors in data_dict.items():
        # 取均值并闭合线条
        values = np.mean(vectors, axis=0).tolist()
        values += values[:1]
        
        # 增大线宽 linewidth=3
        ax.plot(angles, values, linewidth=3, label=label)
        ax.fill(angles, values, alpha=0.15)

    # 2. 优化刻度与标签
    ax.set_xticks(angles[:-1])
    # 显著增大坐标轴标签字体 (size=14)，并增加 padding 避免重叠
    ax.set_xticklabels(categories, size=14) 
    
    # 3. 增大径向刻度（圆圈上的数字）字体
    ax.tick_params(axis='y', labelsize=12, colors='grey')
    
    # 4. 增大标题字体 (size=20) 并增加间距
    plt.title(title, size=20, pad=30)
    
    # 5. 优化图例：增大字体 (fontsize=14)，调整位置
    # 将 loc 改为 'lower center' 并配合 bbox_to_anchor 放在图表下方
    plt.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1), fontsize=14, frameon=True)

    # 6. 自动调整布局防止截断
    plt.tight_layout()
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

# --- 4. 绘图函数：聚类分析 ---
def run_clustering(data, n_clusters=3):
    pca = PCA(n_components=2)
    coords = pca.fit_transform(data)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(data)
    
    plt.figure(figsize=(10, 7))
    sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=clusters, palette='viridis', s=60)
    plt.title("PCA Clustering of CDR-H3 Topological Subtypes")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%})")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%})")
    plt.savefig("h3_clustering_pca.jpg", dpi=300)
    plt.close()

# ==========================================
# 执行分析任务
# ==========================================

# --- Task 1: FR_Global VS CDR_Global ---
print("Task 1: Global Paratope Analysis")
ratio = np.mean(data_rel['cdr_global'], axis=0) / (np.mean(data_rel['fr_global'], axis=0) + 1e-9)
print(f"Edge Density Ratio (O0): {ratio[0]:.2f}x")
plot_radar({'FR_Global': data_log['fr_global'], 'CDR_Global': data_log['cdr_global']}, 
           "Global Topological Fingerprint (Relative Density)", "task1_radar.jpg")

# --- 在 aaa.py 的主逻辑中 ---
# print("Task 1: Global Paratope Analysis")
# # 这里的 ratio 计算保持不变，它依然会显示 1.91x
# ratio = np.mean(data_rel['cdr_global'], axis=0) / (np.mean(data_rel['fr_global'], axis=0) + 1e-9)
# print(f"Edge Density Ratio (O0): {ratio[0]:.2f}x")

# # 绘图调用：此时 data_log 已经是归一化后的密度对数了
# plot_radar({
#     'FR_Global': data_log['fr_global'], 
#     'CDR_Global': data_log['cdr_global']
# }, "Relative Topological Density Fingerprint", "task1_radar.jpg")


# --- Task 2: H3_Context VS CDR_BG ---
print("\nTask 2: H3 Specificity Analysis")
stats_h3_bg = compute_stats(data_rel['cdrh3_with_context'], data_rel['cdr_local_background'])
# 筛选显著且效应量大的轨道
significant_orbits = stats_h3_bg[stats_h3_bg['p_value'] < 0.05].sort_values('cohen_d', ascending=False)
print(significant_orbits)

# 小提琴图演示 (针对 Orbit 6 和 14)
# for orbit_idx in [8, 14]:
#     plt.figure(figsize=(8, 6))
#     plot_df = pd.DataFrame({
#         'Value': np.concatenate([data_rel['cdrh3_with_context'][:, orbit_idx], data_rel['cdr_local_background'][:, orbit_idx]]),
#         'Group': ['H3_Context']*len(data_rel['cdrh3_with_context']) + ['CDR_Background']*len(data_rel['cdr_local_background'])
#     })
#     sns.violinplot(x='Group', y='Value', data=plot_df, inner="quartile")
#     plt.title(f"Distribution of Orbit {orbit_idx} Frequency")
#     plt.savefig(f"task2_violin_O{orbit_idx}.jpg", dpi=300)
#     plt.close()
for orbit_idx in [8, 14]:
    # 提取统计值
    p_val = stats_h3_bg.loc[orbit_idx, 'p_value']
    cohen_d = stats_h3_bg.loc[orbit_idx, 'cohen_d']
    
    plt.figure(figsize=(8, 6))
    plot_df = pd.DataFrame({
        'Value': np.concatenate([data_rel['cdrh3_with_context'][:, orbit_idx], data_rel['cdr_local_background'][:, orbit_idx]]),
        'Group': ['H3_Context']*len(data_rel['cdrh3_with_context']) + ['CDR_Background']*len(data_rel['cdr_local_background'])
    })
    
    ax = sns.violinplot(x='Group', y='Value', data=plot_df, inner="quartile")

    title_str = f"Orbit {orbit_idx} Frequency Distribution\n(p = {p_val:.2e}, Cohen's d = {cohen_d:.3f})"
    plt.title(title_str, fontsize=20)
    plt.savefig(f"task2_violin_O{orbit_idx}.jpg", dpi=300)
    plt.close()



print("\nTask 2: H3 Specificity Analysis - Generating Combined Plot")

# 1. 确定要绘制的轨道列表 (取显著性最高或排名前15个轨道)
# 如果 significant_orbits 轨道数少于15，则取全部
plot_orbits = stats_h3_bg.index[:15]

# 2. 创建 3x5 的画布 (figsize 需足够大以容纳大字体)
fig, axes = plt.subplots(3, 5, figsize=(30, 20))
axes = axes.flatten()  # 将 3x5 矩阵展平为 15 个元素的数组，方便遍历

for i, orbit_idx in enumerate(plot_orbits):
    ax = axes[i]
    
    # 提取当前轨道的统计值
    p_val = stats_h3_bg.loc[orbit_idx, 'p_value']
    cohen_d = stats_h3_bg.loc[orbit_idx, 'cohen_d']
    
    # 准备数据
    plot_df = pd.DataFrame({
        'Value': np.concatenate([
            data_rel['cdrh3_with_context'][:, orbit_idx], 
            data_rel['cdr_local_background'][:, orbit_idx]
        ]),
        'Group': ['H3_Context']*len(data_rel['cdrh3_with_context']) + 
                 ['CDR_Background']*len(data_rel['cdr_local_background'])
    })
    
    # 在指定的 ax 上绘图
    sns.violinplot(x='Group', y='Value', data=plot_df, inner="quartile", ax=ax)
    
    # --- 字体与样式优化 ---
    # 使用 LaTeX 渲染数学符号，增大标题字体 (fontsize=18)
    title_str = f"Orbit {orbit_idx}\n$p = {p_val:.2e}$\n$Cohen's\\ d = {cohen_d:.3f}$"
    ax.set_title(title_str, fontsize=20, pad=12)
    
    # 坐标轴标签 (fontsize=15)
    ax.set_xlabel('', fontsize=18)  # 子图底部已有分组名，可省略 x 轴总标签
    ax.set_ylabel('Frequency', fontsize=18)
    
    # 刻度值字体 (fontsize=13)
    ax.tick_params(axis='both', labelsize=15)
    
    # 移除顶端和右侧边框使图表更清爽
    sns.despine(ax=ax)

# 3. 处理多余的子图：如果数据不足15个，关闭多余的空白坐标轴
for j in range(i + 1, len(axes)):
    axes[j].axis('off')

# 4. 自动调整布局，防止子图标题与刻度重叠
plt.tight_layout()

# 5. 保存高分辨率大图
plt.savefig("task2_h3_top15_combined.png", dpi=300, bbox_inches='tight')
print(f"Combined plot saved as 'task2_h3_top15_combined.png' containing {len(plot_orbits)} orbits.")
plt.close()


# 聚类分析：看看 H3 是否存在不同的拓扑亚型
# run_clustering(data_rel['cdrh3_with_context'])

# --- Task 3: H3_Context VS H3_Isolated ---
print("\nTask 3: Induced-fit (Context Effect)")
diff = np.mean(data_rel['cdrh3_with_context'], axis=0) - np.mean(data_rel['cdrh3_no_context'], axis=0)

plt.figure(figsize=(12, 6))
plt.bar(range(15), diff, color='teal')
plt.xticks(range(15), [f'O{i}' for i in range(15)], fontsize=15)
plt.axhline(0, color='black', linewidth=0.8)
# plt.title("Context Influence on H3 Topology (With Context - Isolated)", fontsize=18)
plt.ylabel("Difference in Relative Frequency", fontsize=15)
plt.savefig("task3_diff_bar.jpg", dpi=300)
plt.close()

print("Analysis Complete. Figures saved to current directory.")