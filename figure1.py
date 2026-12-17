from matplotlib import pyplot as plt


garter_blue = '#1f77b4'  # for desi+ia
a = [
    [0.0, 0.2, 0.7, 1.0],
    [0.0, 0.3, 0.6, 0.9, 1.0],
    [0.0, 0.5, 0.8, 0.9, 1.0],
]

w = [
    [-1.55, -0.5, -1.0, -1.75],
    [-1.85, -1.2, -2.6, -1.3, -1.45],
    [-0.85, -1.2, -0.8, -1.0, -2.05],
]

fig, ax = plt.subplots(figsize=(5, 5))
for _a, _w in zip(a, w):
    ax.plot(_a, _w, marker='+', markersize=10, linestyle='--', markeredgewidth=1,
            color=garter_blue, markeredgecolor='k')
# add label above
ax.annotate('$w_{n-1}$', (a[-1][0], w[-1][0]), textcoords='offset points',
            xytext=(16, 8), ha='center')
ax.annotate('$(a_3, w_3)$', (a[-1][-4], w[-1][-4]), textcoords='offset points',
            xytext=(0, 12), ha='center')
ax.annotate('$(a_2, w_2)$', (a[-1][-3], w[-1][-3]), textcoords='offset points',
            xytext=(0, 12), ha='center')
ax.annotate('$(a_1, w_1)$', (a[-1][-2], w[-1][-2]), textcoords='offset points',
            xytext=(0, 12), ha='center')
ax.annotate('$w_0$', (a[-1][-1], w[-1][-1]), textcoords='offset points',
            xytext=(-16, 0), ha='center')
ax.set(xlabel='$a$', ylabel='$w$',
       xlim=(0, 1), ylim=(-3, 0))
plt.show()
fig.savefig('example_flexknot.pdf', bbox_inches='tight')
