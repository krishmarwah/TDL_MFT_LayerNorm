"""Headless figures from persisted observations and metadata only."""
import hashlib
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm,ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .analysis import summarize
from .experiments import read_csv

BLUE,ORANGE,GREEN,PURPLE = "#0072B2","#D55E00","#009E73","#CC79A7"
COLORS = [BLUE,ORANGE,"#B8B8B8",GREEN,"#171717",PURPLE]


def save(fig,out,number):
    fig.savefig(out/f"figure_{number}.pdf",bbox_inches="tight")
    fig.savefig(out/f"figure_{number}.png",dpi=320,bbox_inches="tight")
    plt.close(fig)


def arrows(ax,tokens,title):
    ax.add_patch(plt.Circle((0,0),1,fill=False,color="#9FA9B0",lw=.8))
    ax.axhline(0,color="#D7DDE1",lw=.5,zorder=0)
    ax.axvline(0,color="#D7DDE1",lw=.5,zorder=0)
    for i,(token,color,style) in enumerate(zip(tokens,[BLUE,ORANGE],["-","--"])):
        ax.annotate("",xy=token,xytext=(0,0),
                    arrowprops=dict(arrowstyle="->",color=color,lw=1.8,linestyle=style))
        # Radially separated endpoint symbols keep coincident consensus tokens visible.
        ax.plot(token[0]*(.90 if i==0 else 1),token[1]*(.90 if i==0 else 1),
                marker="o" if i==0 else "s",color=color,ms=4)
    ax.set(xlim=(-1.16,1.16),ylim=(-1.16,1.16),xticks=[-1,0,1],yticks=[-1,0,1],
           xlabel="$p$ coordinate",ylabel="$q$ coordinate",title=title)
    ax.set_aspect("equal",adjustable="box")


def figure_one(path,out,manifest,summary):
    data = np.load(path/"trajectories.npz")
    states,layers = data["states"],data["layers"]
    fig,axes = plt.subplots(2,3,figsize=(7.7,4.7),layout="constrained",
                            gridspec_kw={"width_ratios":[1,1,1.5]})
    for j,angle in enumerate(data["angles_deg"]):
        arrows(axes[j,0],states[j,0],f"{angle:.0f}° rotation | layer 0")
        arrows(axes[j,1],states[j,-1],f"Layer {layers[-1]}")
        ax = axes[j,2]
        ax.plot(layers,data["cosine"][j],color=BLUE if j==0 else ORANGE,lw=1.8,
                linestyle="-" if j==0 else "--")
        ax.set(xlim=(0,layers[-1]),ylim=(-1.05,1.05),xlabel="Layer",title="Pair agreement",
               yticks=[-1,0,1],yticklabels=["−1 opposite","0","+1 agree"])
        ax.grid(alpha=.18)
    handles = [Line2D([0],[0],color=BLUE,marker="o",label="Token 1"),
               Line2D([0],[0],color=ORANGE,marker="s",linestyle="--",label="Token 2")]
    fig.legend(handles=handles,loc="outside upper center",ncol=2,frameon=False)
    save(fig,out,1)


def figure_two(path,out,manifest,summary):
    factors = read_csv(path/"antipodal_factors.csv")
    long = manifest["config"]["horizons"][-1]
    rows = [r for r in read_csv(path/"opposition_intervals.csv") if int(r["layer"])==long]
    x = [float(r["angle_deg"]) for r in factors]
    fig,axes = plt.subplots(2,1,figsize=(7.1,5.1),sharex=True,layout="constrained")
    ax = axes[0]
    ax.plot(x,[float(r["predicted"]) for r in factors],color=BLUE,lw=1.5,label="Theory: $1+0.1\\kappa$")
    ax.plot(x,[float(r["measured"]) for r in factors],"o",mfc="white",color=ORANGE,ms=3.5,label="Central difference")
    ax.axhline(1,color="#555555",ls=":",lw=1)
    ax.set(ylabel="Signed transverse factor",title="Local attraction begins when the factor falls below one",ylim=(.87,1.23))
    ax.legend(loc="upper right",frameon=False,ncol=2)
    ax = axes[1]
    for method,color,marker,style,label in [("ideal_layernorm",ORANGE,"o","-","Ideal LayerNorm"),
                                            ("ambient_l2_3d",BLUE,"s","--","Ambient L2 (3D)")]:
        selected = [r for r in rows if r["method"]==method]
        x = np.array([float(r["angle_deg"]) for r in selected])
        y = np.array([float(r["opposition_fraction"]) for r in selected])
        lo = np.array([float(r["wilson_low"]) for r in selected])
        hi = np.array([float(r["wilson_high"]) for r in selected])
        ax.errorbar(x,y,yerr=np.maximum(0,np.array([y-lo,hi-y])),color=color,marker=marker,
                    linestyle=style,ms=3.4,lw=1.2,capsize=2,label=label)
    unresolved = sum(int(r["unresolved"]) for r in rows)
    n = manifest["config"]["trials"]
    ax.text(.02,.96,f"n = {n:,} paired starts/angle; 95% Wilson intervals\n"
            f"Unresolved at layer {long:,}: {unresolved} across all conditions",transform=ax.transAxes,va="top",fontsize=9)
    ax.set(ylabel="Observed opposition fraction",xlabel="Rotation $\\omega$ (degrees)",
           ylim=(-.008,max(.14,max(float(r["wilson_high"]) for r in rows)*1.65)),
           title=f"Random-start frequency at layer {long:,}")
    ax.legend(loc="center left",frameon=False)
    for ax in axes:
        ax.axvline(manifest["exact_boundary_deg"],color=PURPLE,ls="--",lw=1)
        ax.set_xlim(0,90)
        ax.grid(alpha=.16)
    axes[0].annotate("$\\omega_*$ = 54.7356°",xy=(manifest["exact_boundary_deg"],1.14),
                     xytext=(59,1.14),color="#8C3972",fontsize=9)
    save(fig,out,2)


def figure_three(path,out,manifest,summary):
    data = np.load(path/"basins.npz")
    alpha,s = data["alpha_rad"],data["s_rad"]
    da,ds = alpha[1]-alpha[0],s[1]-s[0]
    extent = [alpha[0]-da/2,alpha[-1]+da/2,s[0]-ds/2,s[-1]+ds/2]
    cmap = ListedColormap(COLORS)
    norm = BoundaryNorm(np.arange(-.5,6.5,1),6)
    fig,axes = plt.subplots(1,3,figsize=(7.7,3.4),sharex=True,sharey=True,layout="constrained")
    for j,ax in enumerate(axes):
        ax.imshow(data["labels"][j],origin="lower",extent=extent,interpolation="nearest",
                  aspect="auto",cmap=cmap,norm=norm)
        ax.axhline(0,color=COLORS[4],lw=.8,ls="--")
        if j==1:
            ax.axvline(0,color=PURPLE,lw=1,ls=":")
        title = ["45° | $\\kappa=0.5$","$\\omega_*$ | $\\kappa=0$ exactly","90° | $\\kappa=-1$"][j]
        ax.set(title=title,xlabel="$\\alpha$ (radians)",xlim=(-.7,.7),ylim=(-.35,.35),
               xticks=[-.7,0,.7],yticks=[-.35,0,.35])
    axes[0].set_ylabel("$s$ (radians)")
    handles = [Patch(color=c,label=name) for c,name in zip(COLORS,
        ["Principal consensus","Opposition","Unresolved","Nonprincipal agreement", "Exact antipodal fixed line","Rank-one fixed set"])]
    fig.legend(handles=handles,loc="outside lower center",ncol=3,frameon=False,fontsize=8.5)
    fig.suptitle(f"Finite-depth basin geometry | layer {manifest['config']['basin_horizon']:,}",fontsize=11)
    save(fig,out,3)


def figure_four(path,out,manifest,summary):
    rows = read_csv(path/"epsilon_factors.csv")
    modes = ["common transverse","disagreement transverse","common radial","disagreement radial"]
    fig,axes = plt.subplots(2,2,figsize=(7.4,4.0),sharex=True,layout="constrained")
    for ax,mode in zip(axes.ravel(),modes):
        for j,eps in enumerate([.01,.2,.5]):
            r = next(r for r in rows if float(r["epsilon"])==eps and r["mode"]==mode)
            ax.plot([j-.07,j+.07],[float(r["predicted"]),float(r["measured"])],color="#859099",lw=1)
            ax.plot(j-.07,float(r["predicted"]),"o",color=BLUE,mfc="white",ms=5,mew=1.2)
            ax.plot(j+.07,float(r["measured"]),"x",color=ORANGE,ms=5,mew=1.3)
        ax.set(title=mode.capitalize(),xlabel="$\\epsilon$",xlim=(-.4,2.4),
               xticks=[0,1,2],xticklabels=["0.01","0.2","0.5"],ylabel="Signed factor")
        if "transverse" in mode:
            ax.set_ylim(.72,.85)
        else:
            ax.set_ylim(-.01,.33)
        ax.grid(alpha=.16)
    handles = [Line2D([0],[0],ls="",color=BLUE,marker="o",mfc="white",label="Predicted"),
               Line2D([0],[0],ls="",color=ORANGE,marker="x",label="Measured")]
    fig.legend(handles=handles,loc="outside lower center",ncol=2,frameon=False)
    fig.suptitle(f"All four local modes agree | max absolute error {summary['max_epsilon_factor_error']:.2e}",fontsize=10)
    save(fig,out,4)


def plot(run_path):
    start = time.perf_counter()
    path,manifest,summary = summarize(run_path)
    out = path/"figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.titlesize":10,"axes.labelsize":9,
                         "xtick.labelsize":8.5,"ytick.labelsize":8.5,"legend.fontsize":9,
                         "font.family":"DejaVu Sans","pdf.fonttype":42,"ps.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    for fn in (figure_one,figure_two,figure_three,figure_four):
        fn(path,out,manifest,summary)
    provenance = dict(numerical_manifest_sha256=hashlib.sha256((path/"manifest.json").read_bytes()).hexdigest(),
                      renderer_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),
                      runtime_seconds=time.perf_counter()-start,dpi=320,
                      files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.suffix in (".png",".pdf")})
    (path/"plot_manifest.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print(f"Four figures rendered from saved results: {provenance['runtime_seconds']:.3f} s",flush=True)
