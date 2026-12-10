import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Analytický návrh ideálního tvaru budovy (LFI)",
    layout="wide",
    initial_sidebar_state="expanded",
)


def trapz_compat(y: np.ndarray, x: np.ndarray) -> float:
    """Numerická integrace lichoběžníkovým pravidlem (kompatibilní s NumPy 1.x i 2.x)."""
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * np.diff(x)))


def solve_scenario3_bezier(kV: float, w2_min: float):
    """
    Určí řídicí parametry (w1, w2) kvadratické Bézierovy křivky
    phi(u) = (1-u)^2 + 2*u*(1-u)*w1 + u^2*w2
    tak, aby platilo int_0^1 phi(u)^2 du = kV a budova nepřesahovala pozemek (w1 <= 1).
    """
    kV_max_at_w2min = 8.0 / 15.0 + (4.0 / 15.0) * w2_min + (1.0 / 5.0) * (w2_min ** 2)
    kV_min_at_w2min = 1.0 / 5.0 + (1.0 / 15.0) * w2_min + (1.0 / 5.0) * (w2_min ** 2)

    if kV > 1.0:
        return 1.0, 1.0, "overflow", kV_max_at_w2min
    if kV < kV_min_at_w2min:
        return 0.0, w2_min, "underflow", kV_max_at_w2min
    if kV <= kV_max_at_w2min:
        w2 = w2_min
        disc = max(120.0 * kV - 15.0 * (w2 ** 2) + 10.0 * w2 - 15.0, 0.0)
        w1 = (-3.0 * (1.0 + w2) + np.sqrt(disc)) / 4.0
        status = "waist" if w1 < w2 else "ok"
        return float(w1), float(w2), status, kV_max_at_w2min
    else:
        # Při kV > kV_max(w2_min) držíme w1 = 1 (nulový přesah v patě) a zvětšíme střechu w2
        w1 = 1.0
        disc = max(45.0 * kV - 20.0, 0.0)
        w2 = (-2.0 + np.sqrt(disc)) / 3.0
        return float(w1), float(w2), "adjusted_w2", kV_max_at_w2min


def compute_surface_and_metrics(
    H: float,
    R0: float,
    eps: float,
    m: int,
    Theta_rad: float,
    phi_fn,
    dphi_fn,
    alpha: float,
    v_H: float,
    rho: float,
    c_D: float,
    Sh: float,
):
    """Vypočte 3D síť pláště r(u,v) a všechny geometrické i aerodynamické metriky."""
    u_1d = np.linspace(0.0, 1.0, 400)
    phi_u = phi_fn(u_1d)

    # Základní geometrie půdorysu
    A0 = np.pi * (R0 ** 2) * (1.0 + 0.5 * (eps ** 2))
    kV = trapz_compat(phi_u ** 2, u_1d)
    V_actual = A0 * H * kV
    r_max = R0 * (1.0 + eps)
    r_min = R0 * (1.0 - eps)

    # Poloměr zakřivení (zaoblení) v rohu: R_roh = R0 * (1 + eps)^2 / (1 + eps + m^2*eps)
    # Při konvexním optimu eps* = 1/(m^2 + 1) se zjednoduší na R0 * (1 + eps*)^2 / 2
    R_corner = R0 * ((1.0 + eps) ** 2) / (1.0 + eps * (m ** 2 + 1.0)) if eps > 0 else R0

    # 3D mřížka pro vykreslení a přesný plošný integrál |g_u x g_v|
    nu_grid, nv_grid = 65, 110
    u_g = np.linspace(0.0, 1.0, nu_grid)
    v_g = np.linspace(0.0, 1.0, nv_grid)
    U, Vg = np.meshgrid(u_g, v_g, indexing="ij")

    Phi = phi_fn(U)
    dPhi = dphi_fn(U)

    rv = R0 * (1.0 + eps * np.cos(2.0 * np.pi * m * Vg))
    drv = -2.0 * np.pi * m * R0 * eps * np.sin(2.0 * np.pi * m * Vg)

    psi = 2.0 * np.pi * Vg + Theta_rad * U
    c_psi = np.cos(psi)
    s_psi = np.sin(psi)

    X1 = Phi * rv * c_psi
    X2 = Phi * rv * s_psi
    X3 = H * U

    # Tečné vektory g_u = dr/du, g_v = dr/dv
    gu_x = rv * (dPhi * c_psi - Theta_rad * Phi * s_psi)
    gu_y = rv * (dPhi * s_psi + Theta_rad * Phi * c_psi)
    gu_z = np.full_like(U, H)

    gv_x = Phi * (drv * c_psi - 2.0 * np.pi * rv * s_psi)
    gv_y = Phi * (drv * s_psi + 2.0 * np.pi * rv * c_psi)
    gv_z = np.zeros_like(U)

    # Vektorový součin N = g_u x g_v a velikost elementu plochy |N|
    Nx = gu_y * gv_z - gu_z * gv_y
    Ny = gu_z * gv_x - gu_x * gv_z
    Nz = gu_x * gv_y - gu_y * gv_x
    dS_mag = np.sqrt(Nx ** 2 + Ny ** 2 + Nz ** 2)

    # Dvojný integrál plochy fasády S_pl
    inner_v = np.array([trapz_compat(dS_mag[i, :], v_g) for i in range(nu_grid)])
    S_facade = trapz_compat(inner_v, u_g)

    # Aerodynamika: kvazi-2D integrace odporu F_D a klopného momentu M_0 (metoda proužků)
    L0 = 2.0 * R0
    q_H = 0.5 * rho * (v_H ** 2)
    F_D = q_H * c_D * L0 * H * trapz_compat(phi_u * (u_1d ** (2.0 * alpha)), u_1d)
    M_0 = q_H * c_D * L0 * (H ** 2) * trapz_compat(phi_u * (u_1d ** (2.0 * alpha + 1.0)), u_1d)

    # Srovnávací referenční kruhový válec o STEJNÉM objemu V_actual a STEJNÉ výšce H
    R_cyl = np.sqrt(V_actual / (np.pi * H))
    L_cyl = 2.0 * R_cyl
    A0_cyl = np.pi * (R_cyl ** 2)
    S_cyl = 2.0 * np.pi * R_cyl * H
    F_D_cyl = q_H * c_D * L_cyl * H * trapz_compat(u_1d ** (2.0 * alpha), u_1d)
    M_0_cyl = q_H * c_D * L_cyl * (H ** 2) * trapz_compat(u_1d ** (2.0 * alpha + 1.0), u_1d)

    M_0_saving_pct = (1.0 - M_0 / M_0_cyl) * 100.0 if M_0_cyl > 0 else 0.0
    F_D_saving_pct = (1.0 - F_D / F_D_cyl) * 100.0 if F_D_cyl > 0 else 0.0

    # Strouhalova frekvence po výšce f(u) (od u = 0.05 kvůli nule u země při alpha > 0)
    u_freq = np.linspace(0.05, 1.0, 200)
    phi_freq = np.maximum(phi_fn(u_freq), 1e-4)
    v_profile = v_H * (u_freq ** alpha)
    f_u = Sh * v_profile / (2.0 * R0 * phi_freq)
    f_ratio_top_to_base_uniform = float(phi_fn(0.0) / max(phi_fn(1.0), 1e-4))

    # Fázové vyrušení příčné síly od Kármánových vírů (funguje pro eps > 0)
    if eps > 1e-6 and m >= 2:
        arg = 0.5 * m * Theta_rad
        sinc_ideal = 1.0 if abs(arg) < 1e-9 else abs(np.sin(arg) / arg)
        ideal_attenuation_pct = (1.0 - sinc_ideal) * 100.0

        weight = phi_u * (u_1d ** (2.0 * alpha))
        base_amp = trapz_compat(weight, u_1d)
        c_int = trapz_compat(weight * np.cos(m * Theta_rad * u_1d), u_1d)
        s_int = trapz_compat(weight * np.sin(m * Theta_rad * u_1d), u_1d)
        twisted_amp = float(np.hypot(c_int, s_int))
        real_attenuation_pct = (1.0 - twisted_amp / base_amp) * 100.0 if base_amp > 0 else 0.0
    else:
        ideal_attenuation_pct = 0.0
        real_attenuation_pct = 0.0

    return {
        "X1": X1,
        "X2": X2,
        "X3": X3,
        "u_1d": u_1d,
        "phi_u": phi_u,
        "A0": A0,
        "V_actual": V_actual,
        "kV": kV,
        "r_max": r_max,
        "r_min": r_min,
        "R_corner": R_corner,
        "S_facade": S_facade,
        "F_D_kN": F_D / 1000.0,
        "M_0_MNm": M_0 / 1e6,
        "R_cyl": R_cyl,
        "A0_cyl": A0_cyl,
        "S_cyl": S_cyl,
        "F_D_cyl_kN": F_D_cyl / 1000.0,
        "M_0_cyl_MNm": M_0_cyl / 1e6,
        "M_0_saving_pct": M_0_saving_pct,
        "F_D_saving_pct": F_D_saving_pct,
        "u_freq": u_freq,
        "f_u": f_u,
        "f_ratio_uniform": f_ratio_top_to_base_uniform,
        "ideal_attenuation_pct": ideal_attenuation_pct,
        "real_attenuation_pct": real_attenuation_pct,
    }


# ==============================================================================
# HLAVIČKA APLIKACE
# ==============================================================================
st.title("Analytický návrh ideálního tvaru výškové budovy")
st.caption(
    "Výpočetní nástroj k semestrální práci z předmětu Fluidní inženýrství (LFI) — "
    "zadej okrajové podmínky investora (V, A₀, H) a získej optimální 3D geometrii pláště r(u,v)."
)

# ==============================================================================
# BOČNÍ PANEL — POUZE ZADÁNÍ INVESTORA (ZBYTEK JE ANALYTICKY ZAMKNUTÝ)
# ==============================================================================
with st.sidebar:
    st.header("Zadání investora")
    scenario = st.radio(
        "Co je v projektu pevně dáno?",
        [
            "V, A₀ i H (Scénář 3 — Bézierův profil)",
            "V a H, pozemek A₀ volný (Scénář 2)",
            "Pouze objem V (Scénář 1 — hledá se H*)",
        ],
        index=0,
    )

    w1_used, w2_used, bezier_status, kV_max_lim = None, None, None, None

    if scenario.startswith("V, A₀ i H"):
        V_in = st.number_input("Požadovaný obytný objem V [m³]", 5000.0, 500000.0, 35000.0, 1000.0)
        A0_in = st.number_input("Plocha základny A₀ [m²]", 100.0, 10000.0, 600.0, 25.0)
        H_in = st.number_input("Výška budovy H [m]", 20.0, 400.0, 100.0, 5.0)
    elif scenario.startswith("V a H"):
        V_in = st.number_input("Požadovaný obytný objem V [m³]", 5000.0, 500000.0, 40000.0, 1000.0)
        H_in = st.number_input("Výška budovy H [m]", 20.0, 400.0, 100.0, 5.0)
        lam_in = st.slider("Poměr zúžení vrcholu λ = R_top / R₀ [-]", 0.25, 1.00, 0.50, 0.05)
    else:
        V_in = st.number_input("Požadovaný obytný objem V [m³]", 5000.0, 500000.0, 40000.0, 1000.0)
        lam_in = st.slider("Poměr zúžení vrcholu λ = R_top / R₀ [-]", 0.25, 1.00, 0.50, 0.05)
        cost_ratio = st.slider(
            "Váhový poměr cena pozemku / statika (C_A / C_w)",
            min_value=1.0e4,
            max_value=5.0e6,
            value=6.0e5,
            step=1.0e4,
            format="%.0f",
            help="Vyšší hodnota odpovídá dražšímu pozemku -> optimální budova je štíhlejší a vyšší.",
        )

    st.divider()
    st.markdown(
        "**Analyticky určené optimum tvaru:**  \n"
        "• Půdorys: zaoblený trojúhelník ($m = 3$)  \n"
        "• Konvexní modulace: $\\varepsilon^* = \\frac{1}{m^2+1} = 0{,}10$  \n"
        "• Šroubové stočení: $\\Theta^* = \\frac{2\\pi}{m} = 120^\\circ$"
    )

    # Schovaná rozšířená nastavení (ve výchozím stavu sbalená)
    with st.expander("Rozšířená nastavení (lokalita a srovnání tvarů)", expanded=False):
        st.caption("Výchozí hodnoty odpovídají analytickému optimu ze zprávy.")
        w2_min_in = st.slider(
            "Min. relativní poloměr střechy λ_min (jádro)",
            0.20,
            0.70,
            0.35,
            0.05,
        )
        compare_shape = st.selectbox(
            "Volba půdorysu (pro srovnání):",
            [
                "Optimum: zaoblený trojúhelník (m = 3, ε* = 0,10)",
                "Srovnání: zaoblený čtverec (m = 4, ε* = 0,059)",
                "Srovnání: čistý kruh (ε = 0)",
            ],
            index=0,
        )
        if compare_shape.startswith("Srovnání: čistý kruh"):
            m_val = 1
            eps_val = 0.0
            Theta_deg = 0.0
        elif "m = 4" in compare_shape:
            m_val = 4
            eps_val = 1.0 / (m_val ** 2 + 1.0)
            Theta_deg = 360.0 / m_val
        else:
            m_val = 3
            eps_val = 1.0 / (m_val ** 2 + 1.0)
            Theta_deg = 360.0 / m_val

        st.markdown("**Parametry lokality a proudění:**")
        alpha_val = st.slider(
            "Exponent mezní vrstvy α [-]",
            0.00,
            0.35,
            0.20,
            0.05,
            help="0 = rovnoměrný vítr, 0.15–0.20 = otevřená krajina, 0.25–0.35 = městská zástavba.",
        )
        v_H_val = st.number_input("Rychlost větru na vrcholu v_H [m/s]", 5.0, 60.0, 20.0, 1.0)
        rho_val = st.number_input("Hustota vzduchu ρ [kg/m³]", 0.9, 1.5, 1.225, 0.005, format="%.3f")
        c_D_val = st.number_input("Odhad součinitele odporu c_D [-]", 0.4, 2.2, 0.85, 0.05)
        Sh_val = st.number_input("Strouhalovo číslo Sh [-]", 0.10, 0.30, 0.18, 0.01)

# ==============================================================================
# VÝPOČET OPTIMA PODLE ZVOLENÉHO SCÉNÁŘE
# ==============================================================================
if scenario.startswith("Pouze objem V"):
    H_calc = (2.0 * cost_ratio / (3.0 + 4.0 * alpha_val)) ** (2.0 / (5.0 + 4.0 * alpha_val))
    kV_target = (1.0 + lam_in + lam_in ** 2) / 3.0
    A0_calc = V_in / (H_calc * kV_target)
    R0_calc = np.sqrt(A0_calc / (np.pi * (1.0 + 0.5 * (eps_val ** 2))))
    phi_fn = lambda u: 1.0 - (1.0 - lam_in) * u
    dphi_fn = lambda u: np.full_like(np.asarray(u, dtype=float), -(1.0 - lam_in))
    profile_desc = f"Lineární zúžení λ = {lam_in:.2f} (optimální výška H* = {H_calc:.1f} m)"
elif scenario.startswith("V a H"):
    H_calc = H_in
    kV_target = (1.0 + lam_in + lam_in ** 2) / 3.0
    A0_calc = V_in / (H_calc * kV_target)
    R0_calc = np.sqrt(A0_calc / (np.pi * (1.0 + 0.5 * (eps_val ** 2))))
    phi_fn = lambda u: 1.0 - (1.0 - lam_in) * u
    dphi_fn = lambda u: np.full_like(np.asarray(u, dtype=float), -(1.0 - lam_in))
    profile_desc = f"Lineární zúžení λ = {lam_in:.2f}"
else:
    H_calc = H_in
    kV_target = V_in / (A0_in * H_in)
    w1_used, w2_used, bezier_status, kV_max_lim = solve_scenario3_bezier(kV_target, w2_min_in)
    R0_calc = np.sqrt(A0_in / (np.pi * (1.0 + 0.5 * (eps_val ** 2))))
    phi_fn = lambda u, w1=w1_used, w2=w2_used: (1.0 - u) ** 2 + 2.0 * u * (1.0 - u) * w1 + (u ** 2) * w2
    dphi_fn = lambda u, w1=w1_used, w2=w2_used: -2.0 * (1.0 - u) + 2.0 * (1.0 - 2.0 * u) * w1 + 2.0 * u * w2
    profile_desc = f"Bézierův profil (w₁ = {w1_used:.3f}, w₂ = {w2_used:.3f})"

res = compute_surface_and_metrics(
    H=H_calc,
    R0=R0_calc,
    eps=eps_val,
    m=m_val,
    Theta_rad=np.deg2rad(Theta_deg),
    phi_fn=phi_fn,
    dphi_fn=dphi_fn,
    alpha=alpha_val,
    v_H=v_H_val,
    rho=rho_val,
    c_D=c_D_val,
    Sh=Sh_val,
)

# Stavové hlášky pro hranice Scénáře 3
if bezier_status == "overflow":
    st.error(
        f"Zadaný objem V = {V_in:,.0f} m³ nelze umístit do obálky A₀·H = {A0_in * H_in:,.0f} m³ "
        f"(κ_V = {kV_target:.3f} > 1) bez překročení pozemku. Profil byl omezen na prizma (w₁ = w₂ = 1)."
    )
elif bezier_status == "underflow":
    st.warning(
        f"Zadaný poměr vyplnění κ_V = {kV_target:.3f} je nižší než minimum dosažitelné pro λ_min = {w2_min_in:.2f}. "
        f"Zmenši A₀, H nebo λ_min v rozšířeném nastavení."
    )
elif bezier_status == "adjusted_w2":
    st.info(
        f"Podmínka nepřekročení pozemku (w₁ ≤ 1): pro λ_min = {w2_min_in:.2f} je max. κ_V bez přesahu {kV_max_lim:.3f}. "
        f"Protože κ_V = {kV_target:.3f}, bylo zafixováno w₁* = 1,000 a střecha automaticky rozšířena na w₂* = {w2_used:.3f}."
    )
elif bezier_status == "waist":
    st.warning(
        f"Pro nízké κ_V = {kV_target:.3f} vyšlo w₁ = {w1_used:.3f} < w₂ = {w2_used:.3f} — "
        f"budova se ve střední části zužuje pod šířku střechy."
    )

# ==============================================================================
# HLAVNÍ ZÁLOŽKY
# ==============================================================================
tab1, tab2, tab3 = st.tabs([
    "Optimální tvar a výsledky",
    "Aerodynamika a potlačení vírů",
    "Rovnice, předpoklady a GeoGebra",
])

with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Výška H", f"{H_calc:.1f} m", f"κ_V = {res['kV']:.3f}")
    c2.metric("Patní poloměr R₀", f"{R0_calc:.2f} m", f"r_max = {res['r_max']:.2f} m")
    c3.metric(
        "Zaoblení rohů R_roh",
        f"{res['R_corner']:.2f} m",
        f"m = {m_val}, ε* = {eps_val:.3f}" if eps_val > 0 else "Čistý kruh (ε = 0)",
    )
    c4.metric(
        "Klopný moment M₀",
        f"{res['M_0_MNm']:.1f} MN·m",
        f"{-res['M_0_saving_pct']:+.1f} % vs. válec",
        delta_color="inverse",
    )
    c5.metric(
        "Útlum vírového buzení",
        f"{res['real_attenuation_pct']:.1f} %" if eps_val > 0 else f"f_top/f_base = {res['f_ratio_uniform']:.2f}×",
        f"Θ* = {Theta_deg:.0f}° (α = {alpha_val:.2f})" if eps_val > 0 else "Rozladění zužováním",
    )

    col_3d, col_2d = st.columns([1.25, 1.0])

    with col_3d:
        fig_3d = go.Figure(
            data=[
                go.Surface(
                    x=res["X1"],
                    y=res["X2"],
                    z=res["X3"],
                    colorscale="Viridis",
                    showscale=False,
                    opacity=0.95,
                    contours={
                        "z": {
                            "show": True,
                            "start": 0,
                            "end": H_calc,
                            "size": H_calc / 10,
                            "color": "rgba(255,255,255,0.35)",
                        }
                    },
                )
            ]
        )
        max_xy = max(res["r_max"] * 1.25, H_calc * 0.22)
        fig_3d.update_layout(
            title=f"Výsledný 3D plášť budovy r(u,v) — {profile_desc}",
            scene=dict(
                xaxis=dict(title="x₁ [m]", range=[-max_xy, max_xy]),
                yaxis=dict(title="x₂ [m]", range=[-max_xy, max_xy]),
                zaxis=dict(title="x₃ [m]", range=[0, H_calc * 1.03]),
                aspectmode="manual",
                aspectratio=dict(x=1, y=1, z=min(max(H_calc / (2.0 * max_xy), 1.0), 2.8)),
            ),
            margin=dict(l=0, r=0, t=40, b=0),
            height=560,
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    with col_2d:
        v_p = np.linspace(0.0, 1.0, 300)
        rv_p = R0_calc * (1.0 + eps_val * np.cos(2.0 * np.pi * m_val * v_p))
        phi_top = float(phi_fn(1.0))
        theta_r = np.deg2rad(Theta_deg)

        fig_plan = go.Figure()
        fig_plan.add_trace(
            go.Scatter(
                x=rv_p * np.cos(2.0 * np.pi * v_p),
                y=rv_p * np.sin(2.0 * np.pi * v_p),
                mode="lines",
                name="Půdorys v patě (u = 0)",
                line=dict(color="#1F4E79", width=2.5),
            )
        )
        fig_plan.add_trace(
            go.Scatter(
                x=phi_top * rv_p * np.cos(2.0 * np.pi * v_p + theta_r),
                y=phi_top * rv_p * np.sin(2.0 * np.pi * v_p + theta_r),
                mode="lines",
                name=f"Půdorys střechy (u = 1, Θ* = {Theta_deg:.0f}°)",
                line=dict(color="#D97706", width=2.2, dash="dash"),
            )
        )
        fig_plan.update_layout(
            title="Konvexní půdorys v patě a na střeše",
            xaxis=dict(title="x₁ [m]", scaleanchor="y", scaleratio=1),
            yaxis=dict(title="x₂ [m]"),
            margin=dict(l=10, r=10, t=35, b=10),
            height=270,
            legend=dict(orientation="h", yanchor="bottom", y=-0.35),
        )
        st.plotly_chart(fig_plan, use_container_width=True)

        fig_prof = go.Figure()
        fig_prof.add_trace(
            go.Scatter(
                x=res["phi_u"],
                y=res["u_1d"],
                mode="lines",
                name="Optimální profil φ(u)",
                line=dict(color="#111111", width=2.8),
            )
        )
        fig_prof.add_trace(
            go.Scatter(
                x=np.ones_like(res["u_1d"]),
                y=res["u_1d"],
                mode="lines",
                name="Hranice pozemku (φ = 1)",
                line=dict(color="#94A3B8", width=1.6, dash="dot"),
            )
        )
        fig_prof.update_layout(
            title="Výškový profil relativního poloměru φ(u)",
            xaxis=dict(title="φ(u) = R(u)/R₀ [-]", range=[0, 1.12]),
            yaxis=dict(title="Bezrozměrná výška u = x₃/H [-]", range=[0, 1.03]),
            margin=dict(l=10, r=10, t=35, b=10),
            height=270,
            legend=dict(orientation="h", yanchor="bottom", y=-0.35),
        )
        st.plotly_chart(fig_prof, use_container_width=True)

    st.subheader("Srovnání s referenčním kruhovým válcem o stejném objemu V a výšce H")
    comp_df = pd.DataFrame(
        {
            "Parametr": [
                "Plocha základny A₀ [m²]",
                "Střední patní poloměr R₀ [m]",
                "Max. rohový dosah r_max [m]",
                "Poloměr zaoblení rohu R_roh [m]",
                "Plocha fasády S_pl [m²]",
                "Odporová síla větru F_D [kN]",
                "Klopný ohybový moment M₀ [MN·m]",
            ],
            "Referenční válec (φ = 1)": [
                f"{res['A0_cyl']:.1f}",
                f"{res['R_cyl']:.2f}",
                f"{res['R_cyl']:.2f}",
                f"{res['R_cyl']:.2f}",
                f"{res['S_cyl']:,.0f}",
                f"{res['F_D_cyl_kN']:,.1f}",
                f"{res['M_0_cyl_MNm']:.2f}",
            ],
            "Navržený tvar r(u,v)": [
                f"{res['A0']:.1f}",
                f"{R0_calc:.2f}",
                f"{res['r_max']:.2f}",
                f"{res['R_corner']:.2f}",
                f"{res['S_facade']:,.0f}",
                f"{res['F_D_kN']:,.1f}",
                f"{res['M_0_MNm']:.2f}",
            ],
            "Změna proti válci": [
                f"{(res['A0'] / res['A0_cyl'] - 1.0) * 100.0:+.1f} %",
                f"{(R0_calc / res['R_cyl'] - 1.0) * 100.0:+.1f} %",
                f"{(res['r_max'] / res['R_cyl'] - 1.0) * 100.0:+.1f} %",
                f"{(res['R_corner'] / res['R_cyl'] - 1.0) * 100.0:+.1f} %",
                f"{(res['S_facade'] / res['S_cyl'] - 1.0) * 100.0:+.1f} %",
                f"{-res['F_D_saving_pct']:+.1f} %",
                f"{-res['M_0_saving_pct']:+.1f} %",
            ],
        }
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

with tab2:
    col_a, col_b = st.columns(2)

    with col_a:
        fig_f = go.Figure()
        fig_f.add_trace(
            go.Scatter(
                x=res["f_u"],
                y=res["u_freq"],
                mode="lines",
                name="Navržený tvar f(u)",
                line=dict(color="#1F4E79", width=2.6),
            )
        )
        f_cyl_u = Sh_val * v_H_val * (res["u_freq"] ** alpha_val) / (2.0 * res["R_cyl"])
        fig_f.add_trace(
            go.Scatter(
                x=f_cyl_u,
                y=res["u_freq"],
                mode="lines",
                name="Referenční válec f_válec(u)",
                line=dict(color="#94A3B8", width=2.0, dash="dash"),
            )
        )
        fig_f.update_layout(
            title="1. Frekvenční rozladění Kármánových vírů po výšce f(u)",
            xaxis_title="Lokální frekvence odtrhávání vírů f(u) [Hz]",
            yaxis_title="Bezrozměrná výška u = x₃/H [-]",
            height=420,
        )
        st.plotly_chart(fig_f, use_container_width=True)
        st.markdown(
            f"Zužováním se mění místní průměr $L(u) = 2R_0\\phi(u)$, takže víry se v různých výškách odtrhávají "
            f"na odlišných frekvencích (i pro rovnoměrný vítr je rozptyl $f_{{\\text{{top}}}}/f_{{\\text{{base}}}} = {res['f_ratio_uniform']:.2f}\\times$). "
            f"Tento mechanismus funguje i u čistého kruhu ($\\varepsilon = 0$)."
        )

    with col_b:
        theta_arr = np.linspace(0.5, 220.0, 400)
        theta_rad_arr = np.deg2rad(theta_arr)
        fig_sinc = go.Figure()

        if eps_val > 0 and m_val >= 2:
            arg_arr = 0.5 * m_val * theta_rad_arr
            sinc_arr = np.abs(np.sin(arg_arr) / arg_arr)
            weight_u = res["phi_u"] * (res["u_1d"] ** (2.0 * alpha_val))
            base_w = trapz_compat(weight_u, res["u_1d"])
            real_arr = []
            for th in theta_rad_arr:
                c_i = trapz_compat(weight_u * np.cos(m_val * th * res["u_1d"]), res["u_1d"])
                s_i = trapz_compat(weight_u * np.sin(m_val * th * res["u_1d"]), res["u_1d"])
                real_arr.append(np.hypot(c_i, s_i) / base_w)

            fig_sinc.add_trace(
                go.Scatter(
                    x=theta_arr,
                    y=sinc_arr,
                    mode="lines",
                    name="Idealizovaný model |sin(mΘ/2)/(mΘ/2)|",
                    line=dict(color="#94A3B8", width=2.0, dash="dash"),
                )
            )
            fig_sinc.add_trace(
                go.Scatter(
                    x=theta_arr,
                    y=real_arr,
                    mode="lines",
                    name=f"S vlivem profilu φ(u) a střihu α = {alpha_val:.2f}",
                    line=dict(color="#D97706", width=2.6),
                )
            )
            curr_y = 1.0 - res["real_attenuation_pct"] / 100.0
            fig_sinc.add_trace(
                go.Scatter(
                    x=[Theta_deg],
                    y=[curr_y],
                    mode="markers",
                    name=f"Optimum Θ* = {Theta_deg:.0f}°",
                    marker=dict(color="#DC2626", size=11),
                )
            )
            fig_sinc.update_layout(
                title=f"2. Fázový útlum příčné síly šroubovým stočením (m = {m_val})",
                xaxis_title="Celkový úhel šroubového stočení Θ [°]",
                yaxis_title="Relativní amplituda příčné síly |F_L(Θ)| / F_L0 [-]",
                yaxis=dict(range=[-0.04, 1.06]),
                height=420,
            )
            st.plotly_chart(fig_sinc, use_container_width=True)
            st.markdown(
                f"Pro optimální lineární stočení $\\Theta^* = {Theta_deg:.0f}^\\circ$ dosahuje útlum příčné síly "
                f"**{res['ideal_attenuation_pct']:.1f} %** (rovnoměrný vítr) a **{res['real_attenuation_pct']:.1f} %** "
                f"při započtení profilu $\\phi(u)$ a mezní vrstvy $\\alpha = {alpha_val:.2f}$. "
                f"*(Teoretických 100 % i při $\\alpha > 0$ by vyžadovalo nelineární stočení $\\varphi(u)$, "
                f"v praxi se ale volí lineární šroubovice kvůli shodnému pootočení mezi patry a proměnlivosti $\\alpha$.)*"
            )
        else:
            st.info(
                "Je zvolen čistě kruhový průřez (ε = 0). U kruhu šroubové stočení geometrii pláště nemění, "
                "takže k fázovému vyrušení rotací nedochází a potlačení vírového copu zajišťuje výhradně "
                "výškové zužování φ(u) zobrazené v grafu vlevo."
            )

with tab3:
    st.subheader("1. Výsledná parametrická rovnice optimálního pláště budovy")
    st.latex(
        r"\vec{r}(u,v) = \begin{pmatrix} x_1(u,v) \\ x_2(u,v) \\ x_3(u,v) \end{pmatrix} = "
        r"\begin{pmatrix} \phi(u) \cdot R_0 [1 + 0{,}10\cos(6\pi v)] \cos\!\left(2\pi v + \frac{2\pi}{3} u\right) \\ "
        r"\phi(u) \cdot R_0 [1 + 0{,}10\cos(6\pi v)] \sin\!\left(2\pi v + \frac{2\pi}{3} u\right) \\ H \cdot u \end{pmatrix}, "
        r"\qquad u, v \in \langle 0, 1 \rangle"
    )

    st.subheader("2. Analytické vztahy pro určení jednotlivých parametrů")
    st.markdown("**Rozklad sil z Cauchyho tenzoru napětí (nestlačitelná newtonovská tekutina):**")
    st.latex(
        r"F_i = -\int_{S_T} p \, n_i \, dS + \int_{S_T} \mu \left(\frac{\partial v_i}{\partial x_j} + \frac{\partial v_j}{\partial x_i}\right) n_j \, dS"
    )
    st.markdown("**Podmínka konvexity půdorysu ($\\kappa \\ge 0$), zaoblení rohu $R_{\\text{roh}}$ a patní poloměr $R_0$:**")
    st.latex(
        r"\varepsilon^*(m) = \frac{1}{m^2 + 1}, \qquad R_{\text{roh}} = \frac{R_0(1 + \varepsilon^*)^2}{2}, "
        r"\qquad R_0 = \sqrt{\frac{A_0}{\pi\left(1 + \frac{\varepsilon^2}{2}\right)}}, \qquad r_{\max} = R_0(1 + \varepsilon)"
    )
    st.markdown("**Kvadratická Bézierova křivka profilu $\\phi(u)$ pro zadané $(V, A_0, H)$ a $\\kappa_V = V/(A_0 H)$:**")
    st.latex(
        r"\phi(u) = (1-u)^2 + 2u(1-u)w_1 + u^2 w_2, \qquad w_1(w_2, \kappa_V) = \frac{-3(1+w_2) + \sqrt{120\kappa_V - 15w_2^2 + 10w_2 - 15}}{4}"
    )
    st.markdown("**Pojistka nepřekročení pozemku ($\\phi'(0) \\le 0 \\iff w_1 \\le 1$) a úprava střechy pro $\\kappa_V > \\kappa_{V,\\max}$:**")
    st.latex(
        r"\kappa_{V,\max}(w_2) = \frac{8}{15} + \frac{4}{15}w_2 + \frac{1}{5}w_2^2, \qquad "
        r"w_2^*(\kappa_V) = \frac{-2 + \sqrt{45\kappa_V - 20}}{3}, \qquad \Theta^* = \frac{2\pi}{m}"
    )

    st.subheader("3. Zavedené fyzikální předpoklady a meze modelu")
    st.markdown(
        """
        * **Nestlačitelnost vzduchu ($\\partial v_i / \\partial x_i = 0$):** Vzduch se kolem budovy chová barotropně ($d\\rho = dp/c^2$) a pro $v \\le 40\\ \\text{m}\\cdot\\text{s}^{-1}$ ($Ma \\le 0{,}12 \\ll 0{,}3$) je relativní změna hustoty $\\frac{\\Delta\\rho}{\\rho_0} \\approx \\frac{1}{2}Ma^2 < 0{,}7\\ \\%$.
        * **Dominance tlakové složky odporu ($Re \\sim 10^7$, Příloha A):** Přímý příspěvek viskózního tření tvoří při $D/L \\approx 1$ pod $1\\text{–}2\\ \\%$ odporu. Viskozitu však nelze z proudění vyloučit ($\\mu \\neq 0$), protože způsobuje odtržení mezní vrstvy a vznik podtlakového úplavu i Kármánových vírů.
        * **Výběr zaobleného trojúhelníku ($m = 3$):** Nejmenší lichý konvexní profil bez rovnoběžných protilehlých stěn s dostatečnou modulací ($\\varepsilon^* = 0{,}10$) pro účinek šroubovice ($\\Theta^* = 120^\\circ$); u čistého kruhu rotace tvar nemění a u $m \\ge 4$ je konvexní modulace příliš malá ($\\varepsilon^* \\le 0{,}059$).
        * **Kvazi-2D aproximace (metoda proužků):** Integrace zatížení po výšce uvažuje nezávislé vodorovné hladiny s konstantním $c_D$ a nezachycuje 3D přetékání přes střechu ani podkovovitý vír u terénu (k přesnému určení $c_D$ a 3D efektů slouží v praxi experimentální měření ve větrném tunelu).
        """
    )

    st.subheader("4. Přímé příkazy pro vykreslení v GeoGebře")
    if scenario.startswith("V, A₀ i H"):
        phi_ggb = f"((1-u)^2 + 2*u*(1-u)*{w1_used:.4f} + u^2*{w2_used:.4f})"
    else:
        phi_ggb = f"(1 - {1.0 - lam_in:.4f}*u)"
    th_rad_str = f"{np.deg2rad(Theta_deg):.4f}"

    ggb_2d = (
        f"Křivka({R0_calc:.3f}*(1 + {eps_val:.3f}*cos(2*pi*{m_val}*v))*cos(2*pi*v), "
        f"{R0_calc:.3f}*(1 + {eps_val:.3f}*cos(2*pi*{m_val}*v))*sin(2*pi*v), v, 0, 1)"
    )
    ggb_3d = (
        f"Povrch({phi_ggb}*{R0_calc:.3f}*(1 + {eps_val:.3f}*cos(2*pi*{m_val}*v))*cos(2*pi*v + {th_rad_str}*u), "
        f"{phi_ggb}*{R0_calc:.3f}*(1 + {eps_val:.3f}*cos(2*pi*{m_val}*v))*sin(2*pi*v + {th_rad_str}*u), "
        f"{H_calc:.2f}*u, u, 0, 1, v, 0, 1)"
    )
    st.markdown("**2D půdorys v patě budovy (GeoGebra Grafický kalkulátor):**")
    st.code(ggb_2d, language="text")
    st.markdown("**3D plášť budovy (GeoGebra 3D kalkulátor):**")
    st.code(ggb_3d, language="text")
