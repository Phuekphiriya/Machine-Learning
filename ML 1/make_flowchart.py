import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

steps = [
    "Start",
    "Load EEG Dataset (features_raw.csv)",
    "Drop 'Unnamed: 32' & Check Missing Values",
    "Standardize Features (StandardScaler)",
    "Elbow Method (k = 2 to 8) -> elbow.png",
    "Train K-Means (k = 3) & Silhouette Score",
    "PCA (2D) & Scatter Plot -> clusters_pca.png",
    "End",
]

fig, ax = plt.subplots(figsize=(8, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, len(steps) * 1.4 + 1)
ax.axis("off")

box_w = 6.8
box_h = 0.78
x_center = 5.0
y_positions = [(len(steps) - i) * 1.4 for i in range(len(steps))]

for idx, (text, y) in enumerate(zip(steps, y_positions)):
  x_left = x_center - box_w / 2
  y_bottom = y - box_h / 2

  if idx == 0 or idx == len(steps) - 1:
    facecolor = "#DCEEFB"
    edgecolor = "#1E6091"
  else:
    facecolor = "#F4F6F9"
    edgecolor = "#2B3A42"

  box = FancyBboxPatch(
      (x_left, y_bottom),
      box_w,
      box_h,
      boxstyle="round,pad=0.08,rounding_size=0.18",
      facecolor=facecolor,
      edgecolor=edgecolor,
      linewidth=1.5,
  )
  ax.add_patch(box)

  ax.text(
      x_center,
      y,
      text,
      ha="center",
      va="center",
      fontsize=10,
      fontweight="bold" if idx in (0, len(steps) - 1) else "normal",
      color="#111827",
  )

  if idx < len(steps) - 1:
    next_y = y_positions[idx + 1]
    ax.annotate(
        "",
        xy=(x_center, next_y + box_h / 2 + 0.08),
        xytext=(x_center, y_bottom - 0.08),
        arrowprops=dict(arrowstyle="->", lw=1.6, color="#374151"),
    )

plt.title(
    "EEG Clustering Workflow (K-Means)",
    fontsize=13,
    fontweight="bold",
    pad=12,
)
plt.tight_layout()
plt.savefig("flowchart.png", dpi=180)
print("Saved flowchart.png successfully.")