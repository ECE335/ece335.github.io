# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "numpy==2.5.3",
#     "matplotlib==3.11.2",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np

    return mo, np


@app.cell
def _(np):
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 16,
            "axes.labelsize": 16,
            "axes.titlesize": 16,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
            "axes.linewidth": 1.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "mathtext.fontset": "dejavusans",
        }
    )

    # Silicon at 300 K, as in the other pn-junction companions.
    VT = 0.0259
    NI = 1.5e10
    EG_EV = 1.12
    E_CHARGE = 1.6e-19
    EPS_S = 11.7 * 8.85e-14
    # Minority-carrier diffusion coefficients (cm^2/s), the values of the gain examples on the slides.
    D_ELECTRON = 20.0
    D_HOLE = 10.0
    # Collector: long neutral region with a fixed diffusion length; only its doping is a slider.
    L_C_UM = 10.0
    X_C_SHOW_UM = 1.5  # neutral collector drawn beyond the B-C space charge region

    BLUE = "#0072B2"  # electrons
    ORANGE = "#D55E00"  # holes
    NAVY = "#0f4c81"
    GRAY = "#6B6B6B"
    PINK = "#CC79A7"
    N_FILL = "#CFE0F5"  # n regions (as on the slides)
    P_FILL = "#F8D9D9"  # p regions

    def sci_tex(x, digits=2):
        x = float(x)
        if not np.isfinite(x) or x == 0.0:
            return "0"
        sign = "-" if x < 0 else ""
        ax = abs(x)
        exp = int(np.floor(np.log10(ax)))
        man = ax / (10.0**exp)
        if round(man, digits) >= 10.0:
            man /= 10.0
            exp += 1
        return rf"{sign}{man:.{digits}f}\times 10^{{{exp}}}"

    def style_ax(ax):
        ax.tick_params(direction="out", length=4, width=1.0)
        ax.grid(True, alpha=0.28, color=GRAY)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    return (
        BLUE,
        D_ELECTRON,
        D_HOLE,
        EG_EV,
        EPS_S,
        E_CHARGE,
        GRAY,
        L_C_UM,
        NAVY,
        NI,
        N_FILL,
        ORANGE,
        PINK,
        P_FILL,
        VT,
        X_C_SHOW_UM,
        plt,
        sci_tex,
        style_ax,
    )


@app.cell
def _(
    D_ELECTRON,
    D_HOLE,
    EG_EV,
    EPS_S,
    E_CHARGE,
    L_C_UM,
    NI,
    VT,
    X_C_SHOW_UM,
    np,
):
    def depletion_edges(N1, N2, Vbarrier):
        """Widths (cm) on side 1 and side 2 of an abrupt junction for barrier V_bi - V_a > 0."""
        if Vbarrier <= 0.0:
            return 0.0, 0.0
        factor = 2.0 * EPS_S / E_CHARGE * float(Vbarrier)
        x1 = np.sqrt(factor * N2 / (N1 * (N1 + N2)))
        x2 = np.sqrt(factor * N1 / (N2 * (N1 + N2)))
        return float(x1), float(x2)

    def bjt_model(kind, NE, NB, NC, VBE, VCB, xE_um, xB_um, LE_um, LB_um, tau0):
        """Ideal BJT (Neamen 12.2-12.3) for kind = "npn" or "pnp". Lengths in, lengths out, in um.

        v_be and v_bc are the forward biases of the two junctions:
        npn v_be = V_BE, v_bc = -V_CB; pnp v_be = -V_BE, v_bc = V_CB.
        """
        s = 1.0 if kind == "npn" else -1.0
        v_be = s * VBE
        v_bc = -s * VCB
        # minority carriers: npn holes in E and C, electrons in B; pnp the reverse
        D_E, D_B, D_C = (D_HOLE, D_ELECTRON, D_HOLE) if kind == "npn" else (D_ELECTRON, D_HOLE, D_ELECTRON)
        E0, B0, C0 = NI**2 / NE, NI**2 / NB, NI**2 / NC  # p_E0, n_B0, p_C0 (npn)
        xE, xB, LE, LB, LC = (v * 1e-4 for v in (xE_um, xB_um, LE_um, LB_um, L_C_UM))

        Vbi_BE = VT * np.log(NE * NB / NI**2)
        Vbi_BC = VT * np.log(NB * NC / NI**2)
        be_ok = v_be < Vbi_BE
        bc_ok = v_bc < Vbi_BC
        xEs, xBs1 = depletion_edges(NE, NB, Vbi_BE - v_be)  # emitter and base sides of the B-E SCR
        xBs2, xCs = depletion_edges(NB, NC, Vbi_BC - v_bc)  # base and collector sides of the B-C SCR
        W_BE = xEs + xBs1

        a_e = float(np.expm1(v_be / VT))  # exp(v_be/V_t) - 1
        a_c = float(np.expm1(v_bc / VT))
        yE, yB = xE / LE, xB / LB

        # currents (A/cm^2), magnitudes in forward active; Neamen 12.3
        J_inj = E_CHARGE * D_B * B0 / LB * (a_e / np.tanh(yB) - a_c / np.sinh(yB))  # J_nE (npn)
        J_col = E_CHARGE * D_B * B0 / LB * (a_e / np.sinh(yB) - a_c / np.tanh(yB))  # J_nC (npn)
        J_back = E_CHARGE * D_E * E0 / LE * a_e / np.tanh(yE)  # J_pE (npn)
        J_r0 = E_CHARGE * W_BE * NI / (2.0 * tau0)
        J_R = J_r0 * np.expm1(v_be / (2.0 * VT))  # < 0 (generation) when the B-E junction is reverse biased
        J_RB = J_inj - J_col
        J_s0 = E_CHARGE * D_B * B0 / (LB * np.tanh(yB))

        with np.errstate(invalid="ignore", divide="ignore"):  # 0/0 at V_BE = 0; gains shown only in forward active
            gamma = J_inj / (J_inj + J_back)
            alpha_T = J_col / J_inj
            delta = (J_inj + J_back) / (J_inj + J_R + J_back)
            alpha = gamma * alpha_T * delta
            beta = alpha / (1.0 - alpha)
        # short-base, short-emitter approximations from the slides
        loss_g = NB * D_E * xB / (NE * D_B * xE)
        loss_T = 0.5 * yB**2
        loss_d = (J_r0 / J_s0) * np.exp(-v_be / (2.0 * VT))

        if abs(v_be) < 1e-6 and abs(v_bc) < 1e-6:
            mode = "thermal equilibrium"
        elif v_be > 0 and v_bc <= 0:
            mode = "forward active"
        elif v_be > 0 and v_bc > 0:
            mode = "saturation"
        elif v_be <= 0 and v_bc <= 0:
            mode = "cutoff"
        else:
            mode = "inverse active"

        # ---- positions (um): emitter contact at 0
        X1 = xE_um
        X2 = X1 + xEs * 1e4
        X3 = X2 + xBs1 * 1e4
        X4 = X3 + xB_um
        X5 = X4 + xBs2 * 1e4
        X6 = X5 + xCs * 1e4
        X7 = X6 + X_C_SHOW_UM

        def grid(a, b, n=400):
            """Uniform points plus points packed towards both ends (steep log curves at the edges)."""
            if b <= a:
                return np.array([a])
            u = np.linspace(0.0, 1.0, n)
            g = np.concatenate([u, 0.5 * np.geomspace(1e-6, 1.0, n), 1.0 - 0.5 * np.geomspace(1e-6, 1.0, n)])
            return a + (b - a) * np.unique(np.clip(g, 0.0, 1.0))

        # minority-carrier ratios r = (total)/(equilibrium), written without cancellation
        xe = grid(0.0, X1)
        u = (X1 - xe) * 1e-4  # x' measured from the B-E edge into the emitter
        sE = np.sinh((xE - u) / LE)
        rE = (np.exp(v_be / VT) * sE + (np.sinh(yE) - sE)) / np.sinh(yE)
        dE = E0 * a_e * sE / np.sinh(yE)
        xb = grid(X3, X4)
        x = (xb - X3) * 1e-4
        sa, sb, S = np.sinh((xB - x) / LB), np.sinh(x / LB), np.sinh(yB)
        rB = (np.exp(v_be / VT) * sa + np.exp(v_bc / VT) * sb + (S - sa - sb)) / S
        dB = B0 * (a_e * sa + a_c * sb) / S
        xc = grid(X6, X7)
        ec = np.exp(-(xc - X6) * 1e-4 / LC)
        rC = np.exp(v_bc / VT) * ec + (1.0 - ec)
        dC = C0 * a_c * ec

        # ---- energies (eV): E_F of the emitter is 0; region potentials 0, V_BE, V_BE + V_CB
        EF = {"E": 0.0, "B": -VBE, "C": -(VBE + VCB)}
        types = {"E": "n", "B": "p", "C": "n"} if kind == "npn" else {"E": "p", "B": "n", "C": "p"}
        Nreg = {"E": NE, "B": NB, "C": NC}
        Ei = {}
        for k in "EBC":
            shift = VT * np.log(Nreg[k] / NI)
            Ei[k] = EF[k] - shift if types[k] == "n" else EF[k] + shift

        def junction(xx, a, j, b, E1, E2):
            """E_Fi across an abrupt depletion region from a to b (metallurgical junction at j)."""
            out = np.empty_like(xx)
            d = E2 - E1
            f1 = (j - a) / (b - a) if b > a else 0.5  # share of the step on side 1 (= x1/W)
            m1 = xx <= j
            out[m1] = E1 + d * f1 * ((xx[m1] - a) / (j - a)) ** 2 if j > a else E1
            out[~m1] = E2 - d * (1 - f1) * ((b - xx[~m1]) / (b - j)) ** 2 if b > j else E2
            return out

        xs1 = grid(X1, X3, 200)
        xs2 = grid(X4, X6, 200)
        xa = np.concatenate([xe, xs1, xb, xs2, xc])
        Eia = np.concatenate(
            [
                np.full_like(xe, Ei["E"]),
                junction(xs1, X1, X2, X3, Ei["E"], Ei["B"]),
                np.full_like(xb, Ei["B"]),
                junction(xs2, X4, X5, X6, Ei["B"], Ei["C"]),
                np.full_like(xc, Ei["C"]),
            ]
        )
        Ec = Eia + 0.5 * EG_EV
        Ev = Eia - 0.5 * EG_EV

        # Fermi levels E_Fe, E_Fb, E_Fc: one per region (quasi-Fermi levels under bias, Neamen Fig. 12.4c),
        # separated by eV_BE and eV_CB; plot_bjt draws each across its neutral region and the
        # neighbouring space charge regions, as on the slides.

        return dict(
            kind=kind, NE=NE, NB=NB, NC=NC, VBE=VBE, VCB=VCB, v_be=v_be, v_bc=v_bc, mode=mode,
            xE_um=xE_um, xB_um=xB_um, LE_um=LE_um, LB_um=LB_um, tau0=tau0,
            D_E=D_E, D_B=D_B, D_C=D_C, E0=E0, B0=B0, C0=C0,
            Vbi_BE=Vbi_BE, Vbi_BC=Vbi_BC, be_ok=be_ok, bc_ok=bc_ok, W_BE=W_BE,
            X=(0.0, X1, X2, X3, X4, X5, X6, X7),
            xe=xe, rE=rE, xb=xb, rB=rB, xc=xc, rC=rC, dE=dE, dB=dB, dC=dC,
            xa=xa, Ec=Ec, Ev=Ev, EF=EF, types=types,
            J_inj=J_inj, J_col=J_col, J_back=J_back, J_R=J_R, J_RB=J_RB, J_r0=J_r0, J_s0=J_s0,
            gamma=gamma, alpha_T=alpha_T, delta=delta, alpha=alpha, beta=beta,
            loss_g=loss_g, loss_T=loss_T, loss_d=loss_d,
            low_inj=max(B0 * a_e / NB, E0 * a_e / NE, B0 * a_c / NB, C0 * a_c / NC) < 0.1,
        )

    return (bjt_model,)


@app.cell
def _(BLUE, GRAY, NAVY, N_FILL, ORANGE, PINK, P_FILL, plt, style_ax):
    def labels(m):
        """Carrier letters: base minority (b), emitter/collector minority (e)."""
        return ("n", "p") if m["kind"] == "npn" else ("p", "n")

    def plot_bjt(m):
        X0, X1, X2, X3, X4, X5, X6, X7 = m["X"]
        b, e = labels(m)
        cb = BLUE if b == "n" else ORANGE
        ce = ORANGE if e == "p" else BLUE
        fills = (N_FILL, P_FILL, N_FILL) if m["kind"] == "npn" else (P_FILL, N_FILL, P_FILL)

        _fig, (_axE, _axL, _axG) = plt.subplots(
            3, 1, figsize=(12.4, 15.0), sharex=True, layout="constrained",
            gridspec_kw={"height_ratios": [1.25, 1.0, 1.0]},
        )

        def regions(ax):
            for (a, c), f in zip(((X0, X1), (X3, X4), (X6, X7)), fills):
                ax.axvspan(a, c, color=f, alpha=0.55, lw=0)
            for a, c in ((X1, X3), (X4, X6)):
                ax.axvspan(a, c, color=GRAY, alpha=0.15, lw=0)

        # (a) energy bands
        regions(_axE)
        _axE.plot(m["xa"], m["Ec"], color="black", lw=2.2)
        _axE.plot(m["xa"], m["Ev"], color="black", lw=2.2)
        _span = X7 - X0
        _xr = X7 + 0.01 * _span
        _axE.text(_xr, m["Ec"][-1], r"$E_c$", va="center", ha="left")
        _axE.text(_xr, m["Ev"][-1], r"$E_v$", va="center", ha="left")
        # Fermi levels of E, B, C (quasi-Fermi levels under bias): each flat over its neutral region
        # and the neighbouring space charge regions, as on the slides and in Neamen Fig. 12.4c.
        EF = m["EF"]
        _qcol = {"n": NAVY, "p": PINK}
        if m["mode"] == "thermal equilibrium":
            _axE.plot([X0, X7], [EF["E"], EF["E"]], color=GRAY, ls="--", lw=2.0)
            _axE.text(X0 + 0.01 * _span, EF["E"], r"$E_F$", color=GRAY, ha="left",
                      va="top" if m["types"]["E"] == "n" else "bottom")
        else:
            for k, (a, c), lab, ha, xt in (
                ("E", (X0, X3), r"$E_{Fe}$", "left", X0 + 0.01 * _span),
                ("B", (X1, X6), r"$E_{Fb}$", "center", 0.5 * (X3 + X4)),
                ("C", (X4, X7), r"$E_{Fc}$", "right", X7),
            ):
                _col = _qcol[m["types"][k]]
                _axE.plot([a, c], [EF[k], EF[k]], color=_col, ls="--", lw=2.2)
                # n region: E_c is just above E_F, so label below the line; p region: above it
                _axE.text(xt, EF[k], lab, color=_col, ha=ha,
                          va="top" if m["types"][k] == "n" else "bottom")
            def _vlab(V, name):
                return rf"$eV_{{{name}}}$" if V > 0 else rf"$e|V_{{{name}}}|$"

            for (y1, y2), xa_, lab in (
                ((EF["E"], EF["B"]), X2, _vlab(m["VBE"], "BE")),
                ((EF["B"], EF["C"]), X6, _vlab(m["VCB"], "CB")),
            ):
                if abs(y1 - y2) > 0.04:
                    _axE.annotate("", xy=(xa_, y2), xytext=(xa_, y1),
                                  arrowprops=dict(arrowstyle="<->", color=GRAY, lw=1.5))
                    _axE.text(xa_ + 0.01 * _span, 0.5 * (y1 + y2), lab, color=GRAY, va="center")
        _top = max(m["Ec"].max(), EF["E"], EF["B"], EF["C"]) + 0.35
        _tE, _tB = ("n", "p") if m["kind"] == "npn" else ("p", "n")
        for (a, c), lab in zip(((X0, X1), (X3, X4), (X6, X7)),
                               (f"E ({_tE})", f"B ({_tB})", f"C ({_tE})")):
            _axE.text(0.5 * (a + c), _top, lab, ha="center", va="bottom", fontsize=15)
        _axE.set_ylim(min(m["Ev"].min(), EF["E"], EF["B"], EF["C"]) - 0.25, _top + 0.45)
        _axE.set_ylabel("Energy (eV)")
        _axE.set_title(rf"(a)  Energy bands, {m['kind']}, {m['mode']}")
        style_ax(_axE)

        # (b) excess minority carriers, linear
        regions(_axL)
        _dE, _dB, _dC = m["dE"], m["dB"], m["dC"]
        _axL.plot(m["xe"], _dE, color=ce, lw=2.4, label=rf"$\delta {e}_E(x')$")
        _axL.plot(m["xb"], _dB, color=cb, lw=2.4, label=rf"$\delta {b}_B(x)$")
        _axL.plot(m["xc"], _dC, color=ce, lw=2.4, ls="-.", label=rf"$\delta {e}_C(x'')$")
        _axL.axhline(0.0, color=GRAY, lw=0.8)
        _axL.set_ylabel(r"Excess (cm$^{-3}$)")
        _axL.set_title("(b)  Excess minority carriers")
        _axL.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        _axL.legend(loc="upper right", fontsize=15, framealpha=0.9)
        style_ax(_axL)

        # (c) total minority carriers, log
        regions(_axG)
        _pE, _nB, _pC = m["E0"] * m["rE"], m["B0"] * m["rB"], m["C0"] * m["rC"]
        _axG.semilogy(m["xe"], _pE, color=ce, lw=2.4, label=rf"${e}_E$")
        _axG.semilogy(m["xb"], _nB, color=cb, lw=2.4, label=rf"${b}_B$")
        _axG.semilogy(m["xc"], _pC, color=ce, lw=2.4, ls="-.", label=rf"${e}_C$")
        for (a, c), v, col, lab in (((X0, X1), m["E0"], ce, rf"${e}_{{E0}}$"),
                                    ((X3, X4), m["B0"], cb, rf"${b}_{{B0}}$"),
                                    ((X6, X7), m["C0"], ce, rf"${e}_{{C0}}$")):
            _axG.plot([a, c], [v, v], color=col, ls=":", lw=1.6)
            _axG.text(c, v, " " + lab, color=col, va="bottom", ha="right", fontsize=15)
        _lo = min(m["E0"], m["B0"], m["C0"]) / 1e3
        _hi = max(_pE.max(), _nB.max(), _pC.max(), m["B0"], m["C0"]) * 30
        _axG.set_ylim(_lo, _hi)
        _axG.set_ylabel(r"Concentration (cm$^{-3}$)")
        _axG.set_xlabel(r"Position from the emitter contact (μm)")
        _axG.set_title("(c)  Minority carriers, log scale (dotted: equilibrium)")
        style_ax(_axG)
        _axG.set_xlim(X0, X7 + 0.06 * (X7 - X0))
        return _fig

    return labels, plot_bjt


@app.cell
def _(labels, mo, sci_tex):
    def warnings(m):
        _w = []
        if not m["be_ok"]:
            _w.append(
                rf"**Outside the model.** The B–E forward bias \({m['v_be']:.2f}\,\mathrm{{V}}\) is not below \(V_{{bi}} = {m['Vbi_BE']:.3f}\,\mathrm{{V}}\). The B–E space charge region is drawn with zero width."
            )
        if not m["bc_ok"]:
            _w.append(
                rf"**Outside the model.** The B–C forward bias \({m['v_bc']:.2f}\,\mathrm{{V}}\) is not below \(V_{{bi}} = {m['Vbi_BC']:.3f}\,\mathrm{{V}}\)."
            )
        if not m["low_inj"]:
            _w.append(
                r"**Low injection fails.** At a forward-biased junction the injected minority carriers reach more than 10% of the majority doping (emitter, base, or collector). Lower the forward bias or raise the doping."
            )
        return [mo.md(t) for t in _w]

    def gains_view(m):
        b, e = labels(m)
        Jinj, Jback, Jcol = rf"J_{{{b}E}}", rf"J_{{{e}E}}", rf"J_{{{b}C}}"
        VF = r"V_{BE}" if m["kind"] == "npn" else r"V_{EB}"  # B-E forward bias, positive in forward active
        _cur = mo.md(
            rf"""
    | Current | Meaning | Value (A/cm²) |
    |:--|:--|--:|
    | \({Jinj}\) | {'electrons' if b == 'n' else 'holes'} injected from E into the base | \({sci_tex(m['J_inj'])}\) |
    | \({Jcol}\) | the part that reaches the collector | \({sci_tex(m['J_col'])}\) |
    | \(J_{{RB}} = {Jinj} - {Jcol}\) | recombination in the neutral base | \({sci_tex(m['J_RB'])}\) |
    | \({Jback}\) | {'holes' if e == 'p' else 'electrons'} injected from the base into E | \({sci_tex(m['J_back'])}\) |
    | \(J_R = J_{{r0}}\left[\exp(e{VF}/2kT) - 1\right]\) | recombination in the B–E space charge region (negative: generation) | \({sci_tex(m['J_R'])}\) |
    """
        )
        _sign = mo.md(
            r"Signs: each current is positive in its forward-active direction (Neamen Fig. 12.19). A negative value flows the other way."
        )
        if m["mode"] != "forward active":
            return mo.vstack(
                [
                    _cur,
                    _sign,
                    mo.md(
                        rf"The transistor is in **{m['mode']}**. \(\gamma\), \(\alpha_T\), \(\delta\), and \(\beta\) describe forward active: set "
                        + (r"\(V_{BE} > 0\) and \(V_{CB} \ge 0\)." if m["kind"] == "npn" else r"\(V_{BE} < 0\) and \(V_{CB} \le 0\).")
                    ),
                ]
            )
        def _short(factor, symbol, value):
            """Short forms hold when the factor is close to 1; blank below 0.9."""
            return f"{value:.5f}" if factor > 0.9 else rf"— (\({symbol} < 0.9\))"

        _all_ok = min(m["gamma"], m["alpha_T"], m["delta"]) > 0.9
        _beta_s = f"{1 / (m['loss_g'] + m['loss_T'] + m['loss_d']):.1f}" if _all_ok else "—"
        _fac = mo.md(
            rf"""
    | Factor | Definition | Value | Short base and emitter | Value |
    |:--|:--|--:|:--|--:|
    | Emitter injection efficiency \(\gamma\) | \(\dfrac{{{Jinj}}}{{{Jinj} + {Jback}}}\) | {m['gamma']:.5f} | \(\dfrac{{1}}{{1 + \dfrac{{N_B D_E x_B}}{{N_E D_B x_E}}}}\) | {_short(m['gamma'], r'\gamma', 1 / (1 + m['loss_g']))} |
    | Base transport factor \(\alpha_T\) | \(\dfrac{{{Jcol}}}{{{Jinj}}}\) | {m['alpha_T']:.5f} | \(1 - \dfrac{{1}}{{2}}\left(\dfrac{{x_B}}{{L_B}}\right)^2\) | {_short(m['alpha_T'], r'\alpha_T', 1 - m['loss_T'])} |
    | Recombination factor \(\delta\) | \(\dfrac{{{Jinj} + {Jback}}}{{{Jinj} + J_R + {Jback}}}\) | {m['delta']:.5f} | \(\dfrac{{1}}{{1 + \dfrac{{J_{{r0}}}}{{J_{{s0}}}}\exp\left(-\dfrac{{e{VF}}}{{2kT}}\right)}}\) | {_short(m['delta'], r'\delta', 1 / (1 + m['loss_d']))} |
    | Common-base gain \(\alpha\) | \(\gamma\,\alpha_T\,\delta\) | {m['alpha']:.5f} | | |
    | Common-emitter gain \(\beta\) | \(\alpha/(1-\alpha)\) | **{m['beta']:.1f}** | \(1\Big/\left[\dfrac{{N_B D_E x_B}}{{N_E D_B x_E}} + \dfrac{{1}}{{2}}\left(\dfrac{{x_B}}{{L_B}}\right)^2 + \dfrac{{J_{{r0}}}}{{J_{{s0}}}}e^{{-e{VF}/2kT}}\right]\) | {_beta_s} |
    """
        )
        _eq = mo.md(
            rf"""
    $$
    J_{{r0}} = \frac{{e\,x_{{BE}}\,n_i}}{{2\tau_0}} = {sci_tex(m['J_r0'])}\ \mathrm{{A/cm^2}},\qquad
    J_{{s0}} = \frac{{eD_B\,{b}_{{B0}}}}{{L_B\tanh(x_B/L_B)}} = {sci_tex(m['J_s0'])}\ \mathrm{{A/cm^2}}
    $$
    """
        )
        _note = mo.md(
            r"For \(x_B \ll L_B\), \(J_{s0} \to eD_B\,n_{B0}/x_B\) (\(p_{B0}\) for the pnp), the form on the slides."
        )
        return mo.vstack([_cur, mo.md("**Gain factors.** The right-hand columns are the short-base and short-emitter forms from the slides. They hold when each factor is close to 1, so they are left blank when \\(\\gamma\\), \\(\\alpha_T\\), or \\(\\delta\\) is below 0.9."), _fac, _eq, _note])

    return gains_view, warnings


@app.cell
def _(mo):
    mo.md(r"""
    # Bipolar Junction Transistor
    **ECE335 - companion to lectures**

    An ideal silicon BJT. Change the doping, the widths, the diffusion lengths, and the bias, and see the energy bands, the minority carrier distributions, and the current gain. The derivations stay on the slides.

    \(x_E\) and \(x_B\) are the **neutral** emitter and base widths, as in Neamen. The space charge regions are added on either side from the depletion approximation. Silicon at \(300\,\mathrm{K}\): \(n_i = 1.5\times 10^{10}\,\mathrm{cm}^{-3}\), \(kT/e = 0.0259\,\mathrm{V}\). Diffusion coefficients: electrons \(20\), holes \(10\,\mathrm{cm^2/s}\). The collector is long, with \(L_C = 10\,\mu\mathrm{m}\). \(\tau_0\) is the lifetime in the B–E space charge region, which sets \(J_R\).
    """)
    return


@app.cell
def _(mo):
    def make_controls(kind):
        s = 1.0 if kind == "npn" else -1.0
        c = dict(
            NE=mo.ui.slider(start=15.0, stop=19.0, step=0.1, value=18.0, show_value=True, label="log₁₀(N_E / cm⁻³)"),
            NB=mo.ui.slider(start=14.0, stop=18.0, step=0.1, value=16.0, show_value=True, label="log₁₀(N_B / cm⁻³)"),
            NC=mo.ui.slider(start=14.0, stop=17.0, step=0.1, value=15.0, show_value=True, label="log₁₀(N_C / cm⁻³)"),
            VBE=mo.ui.slider(
                start=min(-0.2 * s, 0.8 * s), stop=max(-0.2 * s, 0.8 * s), step=0.01, value=0.60 * s,
                show_value=True, label="V_BE (V)",
            ),
            VCB=mo.ui.slider(
                start=min(-0.7 * s, 5.0 * s), stop=max(-0.7 * s, 5.0 * s), step=0.05, value=1.0 * s,
                show_value=True, label="V_CB (V)",
            ),
            xE=mo.ui.slider(start=0.1, stop=5.0, step=0.05, value=0.5, show_value=True, label="x_E (μm)"),
            xB=mo.ui.slider(start=0.1, stop=3.0, step=0.05, value=0.7, show_value=True, label="x_B (μm)"),
            LE=mo.ui.slider(start=0.1, stop=10.0, step=0.1, value=1.0, show_value=True, label="L_E (μm)"),
            LB=mo.ui.slider(start=1.0, stop=50.0, step=0.5, value=10.0, show_value=True, label="L_B (μm)"),
            tau=mo.ui.slider(start=-9.0, stop=-5.0, step=0.1, value=-7.0, show_value=True, label="log₁₀(τ₀ / s)"),
        )
        return mo.ui.dictionary(c)

    def read_controls(ctl):
        v = ctl.value
        return dict(
            NE=10.0 ** v["NE"], NB=10.0 ** v["NB"], NC=10.0 ** v["NC"], VBE=float(v["VBE"]), VCB=float(v["VCB"]),
            xE_um=float(v["xE"]), xB_um=float(v["xB"]), LE_um=float(v["LE"]), LB_um=float(v["LB"]),
            tau0=10.0 ** v["tau"],
        )

    def show_controls(ctl, title, note):
        e = {k: ctl[k] for k in ("NE", "NB", "NC", "VBE", "VCB", "xE", "xB", "LE", "LB", "tau")}
        return mo.vstack(
            [
                mo.md(title),
                mo.md(note),
                mo.md("**Doping**"),
                mo.hstack([e["NE"], e["NB"], e["NC"]], justify="start", gap=1.0, wrap=True),
                mo.md("**Bias**"),
                mo.hstack([e["VBE"], e["VCB"]], justify="start", gap=1.0, wrap=True),
                mo.md("**Widths, diffusion lengths, and lifetime**"),
                mo.hstack([e["xE"], e["xB"], e["LE"], e["LB"], e["tau"]], justify="start", gap=1.0, wrap=True),
            ]
        )

    return make_controls, read_controls, show_controls


@app.cell
def _(make_controls):
    npn_controls = make_controls("npn")
    return (npn_controls,)


@app.cell
def _(npn_controls, show_controls):
    show_controls(
        npn_controls,
        "## 1. npn transistor",
        r"Forward active: \(V_{BE} > 0\) (B–E forward) and \(V_{CB} > 0\) (B–C reverse). The emitter is the reference, at \(0\,\mathrm{V}\).",
    )
    return


@app.cell
def _(bjt_model, npn_controls, read_controls):
    npn = bjt_model("npn", **read_controls(npn_controls))
    return (npn,)


@app.cell
def _(mo, npn, plot_bjt, warnings):
    mo.vstack(
        warnings(npn)
        + [
            mo.md("### Energy bands and minority carriers"),
            plot_bjt(npn),
            mo.md(
                r"Shading: n regions blue, p regions pink, space charge regions grey. \(E_{Fe}\), \(E_{Fb}\), \(E_{Fc}\) are the Fermi levels of the emitter, base, and collector (quasi-Fermi levels under bias, as on the slides and in Neamen Fig. 12.4c). Forward bias puts \(E_{Fe}\) \(eV_{BE}\) above \(E_{Fb}\); reverse bias puts \(E_{Fc}\) \(eV_{CB}\) below \(E_{Fb}\). Panel (c) shows the collector holes too: they are many orders of magnitude fewer than the electrons in the base."
            ),
        ]
    )
    return


@app.cell
def _(gains_view, mo, npn):
    mo.vstack([mo.md("### Currents and current gain"), gains_view(npn)])
    return


@app.cell
def _(make_controls):
    pnp_controls = make_controls("pnp")
    return (pnp_controls,)


@app.cell
def _(pnp_controls, show_controls):
    show_controls(
        pnp_controls,
        "## 2. pnp transistor",
        r"Every polarity flips. Forward active: \(V_{BE} < 0\) (\(V_{EB} > 0\), B–E forward) and \(V_{CB} < 0\) (B–C reverse). Holes are now injected into the base, and their diffusion coefficient is half that of electrons.",
    )
    return


@app.cell
def _(bjt_model, pnp_controls, read_controls):
    pnp = bjt_model("pnp", **read_controls(pnp_controls))
    return (pnp,)


@app.cell
def _(mo, plot_bjt, pnp, warnings):
    mo.vstack(
        warnings(pnp)
        + [
            mo.md("### Energy bands and minority carriers"),
            plot_bjt(pnp),
            mo.md(
                r"The emitter is still the reference, so with \(V_{BE} < 0\) the base and collector bands move **up**. \(E_{Fe}\) sits \(e|V_{BE}|\) below \(E_{Fb}\), and \(E_{Fc}\) sits \(e|V_{CB}|\) above it."
            ),
        ]
    )
    return


@app.cell
def _(gains_view, mo, pnp):
    mo.vstack([mo.md("### Currents and current gain"), gains_view(pnp)])
    return


@app.cell
def _(mo):
    mo.accordion(
        {
            "What the plots are doing": mo.md(
                r"""
    **Minority carriers.** Each neutral region solves the diffusion equation with the boundary values set by the junction voltages: \(n_{B0}\exp(eV_{BE}/kT)\) at the B–E edge of the base and \(n_{B0}\exp(-eV_{CB}/kT)\) at the B–C edge (npn). The emitter is short, with \(\delta p_E = 0\) at the contact, so its profile is a \(\sinh\). The collector is long, so its profile is an exponential with \(L_C\).

    **Bands.** In each neutral region \(E_c\) and \(E_v\) sit where the doping puts them relative to that region's Fermi level. The Fermi levels of E, B, and C are separated by the applied voltages. \(E_c\) bends parabolically across each space charge region, as in the depletion approximation.

    **Fermi levels.** Each region has its own Fermi level, \(E_{Fe}\), \(E_{Fb}\), \(E_{Fc}\), set by its terminal voltage. They are drawn flat over the neutral region and the neighbouring space charge regions, as on the slides.

    **Currents.** \(J_{nE}\) and \(J_{nC}\) are \(eD_B\) times the slope of \(\delta n_B\) at the two edges, so \(J_{RB}\) is their difference. \(J_{pE}\) is \(eD_E\) times the slope of \(\delta p_E\) at the B–E edge. \(J_R = J_{r0}[\exp(eV_{BE}/2kT) - 1]\) uses \(x_{BE}\), the B–E space charge width at this bias; it is negative (generation) under reverse bias. The table uses the full \(\sinh\)/\(\tanh\) forms; the column on the right uses the short-base and short-emitter forms from the slides.
    """
            )
        }
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Check your understanding

    Start from the default settings each time, then open the answers.

    1. npn: lower \(N_E\) from \(10^{18}\) to \(10^{17}\,\mathrm{cm}^{-3}\). Which factor drops, and what happens to \(\beta\)?
    2. npn: widen the base from \(x_B = 0.7\) to \(2.0\,\mu\mathrm{m}\). Which factor drops the most?
    3. npn: lower \(V_{BE}\) to \(0.45\,\mathrm{V}\). Why does \(\delta\) fall, while \(\gamma\) and \(\alpha_T\) do not change?
    4. At the default settings, why is \(\beta\) of the pnp lower than that of the npn?
    """)
    return


@app.cell
def _(bjt_model, mo):
    _base = dict(NE=1e18, NB=1e16, NC=1e15, VBE=0.60, VCB=1.0, xE_um=0.5, xB_um=0.7, LE_um=1.0, LB_um=10.0, tau0=1e-7)
    _d = bjt_model("npn", **_base)
    _a = bjt_model("npn", **{**_base, "NE": 1e17})
    _b = bjt_model("npn", **{**_base, "xB_um": 2.0})
    _c = bjt_model("npn", **{**_base, "VBE": 0.45})
    _p = bjt_model("pnp", **{**_base, "VBE": -0.60, "VCB": -1.0})
    mo.accordion(
        {
            "Answers": mo.md(
                rf"""
    1. \(\gamma\) drops from {_d['gamma']:.4f} to {_a['gamma']:.4f}: \(1-\gamma \propto N_B/N_E\), so ten times fewer emitter donors means ten times more holes injected back into the emitter. \(\beta\) falls from {_d['beta']:.0f} to {_a['beta']:.0f}. This is why the emitter is heavily doped.
    2. \(\alpha_T\) drops the most, from {_d['alpha_T']:.5f} to {_b['alpha_T']:.5f}: \(1-\alpha_T \approx \frac{{1}}{{2}}(x_B/L_B)^2\) is about \((2.0/0.7)^2 = 8\) times larger, because more electrons recombine on the longer path. \(\gamma\) also drops, from {_d['gamma']:.5f} to {_b['gamma']:.5f}, since \(1-\gamma\) is proportional to \(x_B\). \(\beta\) falls from {_d['beta']:.0f} to {_b['beta']:.0f}.
    3. \(J_R\) grows as \(\exp(eV_{{BE}}/2kT)\), the injected current as \(\exp(eV_{{BE}}/kT)\). At low bias the space charge recombination is a larger share: \(\delta\) falls from {_d['delta']:.5f} to {_c['delta']:.5f}. \(\gamma\) and \(\alpha_T\) are ratios of two currents that both go as \(\exp(eV_{{BE}}/kT)\), so they do not depend on \(V_{{BE}}\). \(\beta\) is {_c['beta']:.0f} here: the gain drops at low current.
    4. The pnp injects holes into the base, with \(D_B = 10\), and electrons back into the emitter, with \(D_E = 20\,\mathrm{{cm^2/s}}\). \(1-\gamma \propto D_E/D_B\) is four times larger than for the npn: \(\gamma = {_p['gamma']:.4f}\) against {_d['gamma']:.4f}. \(J_{{s0}} \propto D_B\) is also halved, so \(\delta\) is a little worse. \(\beta\) = {_p['beta']:.0f} against {_d['beta']:.0f}. Electrons diffuse faster, which is one reason npn transistors are more common.
    """
            )
        }
    )
    return


if __name__ == "__main__":
    app.run()
