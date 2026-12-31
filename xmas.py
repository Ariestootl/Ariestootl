import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

layers = [1,3,5,7,9,3,3]
trunk_start = 5

positions = []
for l,n in enumerate(layers):
    xs = torch.linspace(-0.4,0.4,n) if l >= trunk_start else torch.linspace(-0.6*(n-1), 0.6*(n-1), n)
    positions.append(torch.stack([xs,torch.full((n,), -1.5*l)], dim=1))


torch.manual_seed(42)
weights = [torch.rand(layers[i+1], layers[i]) for i in range(len(layers)-1)]

fig, ax = plt.subplots(figsize=(6,7), facecolor="#01081f")
ax.set_facecolor("#01081f")
ax.axis("off")

for l in range(len(layers)-1):
    for x1,y1 in positions[l]:
        for x2,y2 in positions[l+1]:
            ax.plot([x1,x2],[y1,y2], color="#8d5b4c" if l >= trunk_start else "#2ec4b6", alpha=0.35, lw=1.0)

scatters = [
    ax.scatter(p[:,0],p[:,1], s=500 if l==0 else 150, marker="*" if l==0 else "o", edgecolors="white")
    for l, p in enumerate(positions)
]
colors = torch.tensor([[1,0.2,0.3],[1,0.85,0.1],[0.2,0.8,1],[0.4,1,0.4]])

def update(frame):
    t = torch.tensor([[frame * 0.15]])
    h = torch.sin(t)
    for l, (w,sc) in enumerate(zip(weights, scatters[:-1])):
        h = torch.tanh(h @ w.T + 0.5 * torch.sin(t+1))
        if l == 0:
            sc.set_facecolors([[1,0.9,0.2,1]])
        elif l >= trunk_start:
            sc.set_facecolors([[0.55,0.35,0.24,1]] * len(h[0]))
        else:
            idx = (torch.arange(len(h[0])) +  frame // 5) % len(colors)
            bright = (0.5 + 0.5 * h[0]).unsqueeze(1)
            rgba = torch.cat([colors[idx] *bright, torch.ones((len(idx),1))], dim=1)
            sc.set_facecolors(rgba.numpy())
    scatters[-1].set_facecolors([[0.55,0.35,0.24,1]] * layers[-1])
    return scatters

anim = FuncAnimation(fig, update, frames=80, interval=80, blit=False)
plt.show()

