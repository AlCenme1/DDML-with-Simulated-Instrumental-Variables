"""Builds notebooks/figure1_regime_map.ipynb (run from the repository root)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Figura 1. Mapa de regímenes de iSRU780

(A) Agotamiento del medio piloto (20 g/L de extracto de levadura + 10 mM de glicerol y de piruvato). (B) Precios sombra
en el tiempo: escalón en el cambio de régimen. (C) Precio sombra de cada sustrato antes y después del cambio y bloque de
perturbación que le corresponde. (D) dFBA frente al proxy logístico para las tres réplicas piloto.
Datos: `results/dfba/shadow_prices.csv`, `dfba_supplemented.csv`, `dfba_trajectories_pilot.csv` (de `dfba_isru.py`).
""")

code(r"""
import os
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
if os.path.basename(os.getcwd()) == 'notebooks':
    os.chdir('..')
OUT = 'results/figures'
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'legend.frameon': False, 'pdf.fonttype': 42})
INK, INK2, GRID, BAND = '#191919', '#666666', '#e6e6e6', '#f2f2f2'
C_AA, C_SUP = '#257de0', '#f47230'          # aminoácidos / suplementos (validado, CVD ΔE 26.6)
REP = ['#9c9c9c', '#5c5c5c', '#191919']       # réplicas en tinta, sin competir con los colores de identidad

P = pd.read_csv('results/dfba/shadow_prices.csv')
S = pd.read_csv('results/dfba/dfba_supplemented.csv')
T = pd.read_csv('results/dfba/dfba_trajectories_pilot.csv')
SW = P.t[P.EX_glyc_e <= 1e-9].min()
T0, T1 = P.t.min(), P.t.max()
MU, K, LAG, X0 = 0.0398, 0.2008, 21.1, 0.01
ETA = (0.775, 1.139, 1.056)
print('cambio de régimen: %.1f h' % SW)
""")

code(r"""
rows = [('EX_lys__L_e', 'Lysine', 'aa'), ('EX_arg__L_e', 'Arginine', 'aa'), ('EX_asn__L_e', 'Asparagine', 'aa'),
        ('EX_glu__L_e', 'Glutamate', 'aa'), ('EX_pro__L_e', 'Proline', 'aa'), ('EX_asp__L_e', 'Aspartate', 'aa'),
        ('EX_ala__L_e', 'Alanine', 'aa'), ('EX_ser__L_e', 'Serine', 'aa'),
        ('EX_glc__D_e', 'Glucose', 'sup'), ('EX_glyc_e', 'Glycerol', 'sup'), ('EX_pyr_e', 'Pyruvate', 'sup'),
        ('EX_ac_e', 'Acetate', 'sup')]
before = P[P.t < SW]
after = P[P.t >= SW]
ZERO = 0.016   # posición del cero en el eje log del panel C
tab = []
for ex, name, grp in rows:
    b = before[ex]
    tab.append(dict(substrate=name, group=grp, before_med=b.median(), before_min=b.min(), before_max=b.max(),
                    after=after[ex].median()))
tab = pd.DataFrame(tab)
tab.to_csv(os.path.join(OUT, 'fig1_shadow_prices_by_regime.csv'), index=False)
print(tab.round(4).to_string(index=False))
""")

code(r"""
fig = plt.figure(figsize=(7.2, 5.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1], left=0.085, right=0.915,
                      top=0.95, bottom=0.085, wspace=0.42, hspace=0.42)
aA = fig.add_subplot(gs[0, 0])
aB = fig.add_subplot(gs[1, 0], sharex=aA)
aC = fig.add_subplot(gs[0, 1])
aD = fig.add_subplot(gs[1, 1])

def shade(ax, label=False):
    ax.axvspan(SW, T1, color=BAND, lw=0, zorder=0)
    ax.axvline(SW, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    if label:
        ax.text((SW + T1) / 2, 1.0, 'Amino acids\nexhausted', transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=6.5, color=INK2)

# (A) agotamiento del medio
shade(aA, label=True)
aa_rel = S['C_EX_lys__L_e'] / S['C_EX_lys__L_e'].iloc[0]
su_rel = S['C_EX_glyc_e'] / S['C_EX_glyc_e'].iloc[0]
aA.plot(S.t, aa_rel, color=C_AA, lw=1.6, solid_capstyle='round')
aA.plot(S.t, su_rel, color=C_SUP, lw=1.6, solid_capstyle='round')
aA.text(26, 0.36, 'Each yeast-extract\namino acid', color=INK, fontsize=6.8, ha='left')
aA.text(30, 1.04, 'Glycerol, pyruvate', color=INK, fontsize=6.8, ha='left', va='bottom')
aA.set_ylim(-0.03, 1.15)
aA.set_ylabel('Concentration / initial')
aA.yaxis.grid(True, color=GRID, lw=0.5); aA.set_axisbelow(True)
plt.setp(aA.get_xticklabels(), visible=False)

# (B) precios sombra en el tiempo
shade(aB)
def clip0(v):
    return np.where(v <= 1e-9, ZERO * 1.6, v)
for ex in ['EX_arg__L_e', 'EX_asn__L_e', 'EX_glu__L_e', 'EX_pro__L_e', 'EX_asp__L_e', 'EX_ala__L_e']:
    aB.plot(P.t, clip0(P[ex]), color='#c9c9c9', lw=0.8, zorder=2)
aB.plot(P.t, clip0(P.EX_lys__L_e), color=C_AA, lw=1.6, zorder=3)
aB.plot(P.t, clip0(P.EX_glyc_e), color=C_SUP, lw=1.6, zorder=3)
aB.plot(P.t, clip0(P.EX_pyr_e), color=C_SUP, lw=1.2, ls=(0, (3, 1.5)), zorder=3)
aB.set_yscale('log')
aB.set_ylim(ZERO, 12)
aB.set_yticks([ZERO * 1.6, 0.1, 1, 10])
aB.set_yticklabels(['0', '0.1', '1', '10'])
aB.minorticks_off()
aB.text(T0 + 2, 0.30, 'Lysine', color=INK, fontsize=6.8, va='bottom')
aB.text(SW + 2, 5.83 * 1.15, 'Lysine', color=INK, fontsize=6.8, va='bottom')
aB.text(T0 + 2, 0.165, 'Glycerol', color=INK, fontsize=6.8, va='bottom')
aB.text(T0 + 2, 0.062, 'Pyruvate', color=INK, fontsize=6.8, va='center')
aB.text(SW + 2, ZERO * 2.0, 'All other\nsubstrates', color=INK2, fontsize=6.3, va='bottom')
aB.set_xlabel('Time (h)')
aB.set_ylabel(r'Shadow price $\theta_m$')
aB.yaxis.grid(True, color=GRID, lw=0.5); aB.set_axisbelow(True)
aB.set_xlim(T0, T1)

# (C) precio sombra por sustrato antes y después del cambio
ypos = np.arange(len(tab))[::-1]
gap = 0.0
for k, r in tab.iterrows():
    y = ypos[k]
    col = C_AA if r.group == 'aa' else C_SUP
    xb = r.before_med if r.before_med > 1e-9 else ZERO
    xa = r.after if r.after > 1e-9 else ZERO
    if r.before_max - r.before_min > 0.01:
        aC.plot([r.before_min, r.before_max], [y, y], color=col, lw=1.2, solid_capstyle='round')
    aC.plot(xb, y, 'o', ms=5.2, color=col, mec='white', mew=0.8, zorder=3)
    aC.plot(xa, y, 'o', ms=5.2, mfc='white', mec=col, mew=1.2, zorder=3)
aC.set_xscale('log')
aC.set_xlim(ZERO * 0.7, 12)
aC.axvline(ZERO * 1.45, color=INK2, lw=0.5, ls=(0, (1, 1.5)))
aC.set_xticks([ZERO, 0.1, 1, 10]); aC.set_xticklabels(['0', '0.1', '1', '10'])
aC.minorticks_off()
aC.set_yticks(ypos); aC.set_yticklabels(tab.substrate)
aC.tick_params(axis='y', length=0)
aC.set_ylim(-0.7, len(tab) - 0.3)
aC.axhline(ypos[7] - 0.5, color=GRID, lw=0.8)
aC.set_xlabel(r'Shadow price $\theta_m$')
aC.xaxis.grid(True, color=GRID, lw=0.5); aC.set_axisbelow(True)
h1 = mpl.lines.Line2D([], [], marker='o', ls='', ms=5.2, color=INK2, mec='white', label='While amino acids last')
h2 = mpl.lines.Line2D([], [], marker='o', ls='', ms=5.2, mfc='white', mec=INK2, mew=1.2, label='After exhaustion')
aC.legend(handles=[h1, h2], loc='lower right', fontsize=6.5, handletextpad=0.3, borderaxespad=0.2)
aC.text(1.02, (ypos[0] + ypos[7]) / 2, 'Amino\nacids', transform=aC.get_yaxis_transform(), color=C_AA,
        fontsize=6.5, va='center', ha='left', fontweight='bold')
aC.text(1.02, (ypos[8] + ypos[11]) / 2, 'Supple-\nments,\nsugars', transform=aC.get_yaxis_transform(),
        color=C_SUP, fontsize=6.5, va='center', ha='left', fontweight='bold')

# (D) dFBA frente al proxy logístico
order = np.argsort(ETA)
for rank, i in enumerate(order):
    g = T[T.replicate == i + 1]
    eta = ETA[i]
    lg = K / (1 + (K / X0 - 1) * np.exp(-MU * eta * (g.t - LAG)))
    aD.plot(g.t, g.X_od, color=REP[rank], lw=1.5)
    aD.plot(g.t, lg, color=REP[rank], lw=1.0, ls=(0, (3, 2)))
    aD.plot([], [], color=REP[rank], lw=1.5, label=r'$\hat\eta=%.3f$' % eta)
aD.plot([], [], color=INK2, lw=1.5, label='dFBA (solid)')
aD.plot([], [], color=INK2, lw=1.0, ls=(0, (3, 2)), label='Logistic proxy (dashed)')
hD, lD = aD.get_legend_handles_labels()
aD.legend(hD[::-1][:2][::-1] + hD[:3][::-1], lD[::-1][:2][::-1] + lD[:3][::-1], loc='upper left',
          fontsize=6.5, handlelength=1.8)
aD.set_xlim(T0 - 2, T1 + 2)
aD.set_xlabel('Time (h)')
aD.set_ylabel('Biomass (OD$_{600}$)')
aD.yaxis.grid(True, color=GRID, lw=0.5); aD.set_axisbelow(True)

for ax, lab in zip([aA, aC, aB, aD], ['(A)', '(B)', '(C)', '(D)']):
    pass
for ax, lab in zip([aA, aB, aC, aD], ['(A)', '(B)', '(C)', '(D)']):
    bb = ax.get_position()
    dx = 0.075 if ax is not aC else 0.105
    fig.text(bb.x0 - dx, bb.y1 + 0.015, lab, fontsize=9, fontweight='bold', color=INK, ha='left', va='bottom')

fig.savefig(os.path.join(OUT, 'fig_regime_map.pdf'))
fig.savefig(os.path.join(OUT, 'fig_regime_map.png'), dpi=200)
plt.show()
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, 'notebooks/figure1_regime_map.ipynb')
print('ok')
