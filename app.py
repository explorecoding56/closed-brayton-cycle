# ============================================================
# CLOSED BRAYTON CYCLE FOR SPACE NUCLEAR POWER
# 10 kWe He-Xe Interactive Thermodynamic Simulator
# ============================================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Closed Brayton Cycle | Space Nuclear Power",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PROFESSIONAL UI STYLE
# ============================================================

st.markdown("""
<style>

/* ---------- MAIN PAGE ---------- */

.stApp {
    background-color: #ffffff;
    color: #172033;
}

.block-container {
    max-width: 1550px;
    padding-top: 1rem;
    padding-left: 1.5rem;
    padding-right: 1.5rem;
    padding-bottom: 2rem;
}


/* ---------- SIDEBAR ---------- */

[data-testid="stSidebar"] {
    background-color: #f5f8fb;
    border-right: 1px solid #dce5ed;
}

[data-testid="stSidebar"] input {
    background-color: #ffffff !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #102a43;
}


/* ---------- HERO HEADER ---------- */

.hero {
    background:
        linear-gradient(
            120deg,
            #07182b 0%,
            #0c3153 55%,
            #115e82 100%
        );

    border-radius: 14px;
    padding: 26px 34px;
    margin-bottom: 22px;

    border: 1px solid #163f60;

    box-shadow:
        0 4px 16px rgba(15, 43, 70, 0.13);
}

.hero-badge {
    display: inline-block;

    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.16em;

    color: #bae6fd;

    background: rgba(255,255,255,0.08);

    border:
        1px solid rgba(186,230,253,0.25);

    border-radius: 20px;

    padding: 5px 11px;

    margin-bottom: 10px;
}

.hero-title {
    color: white;

    font-size: 2.35rem;

    line-height: 1.05;

    font-weight: 750;

    letter-spacing: -0.025em;
}

.hero-subtitle {
    color: #e0f2fe;

    font-size: 1.1rem;

    font-weight: 500;

    margin-top: 8px;
}

.hero-description {
    color: #a8c5da;

    font-size: 0.82rem;

    margin-top: 11px;
}


/* ---------- SECTION HEADINGS ---------- */

.section-heading {
    color: #0b2942;

    font-size: 1.2rem;

    font-weight: 700;

    border-left: 4px solid #1479a8;

    padding-left: 10px;

    margin-top: 1.1rem;

    margin-bottom: 0.8rem;
}


/* ---------- METRIC CARDS ---------- */

[data-testid="stMetric"] {

    background:
        linear-gradient(
            180deg,
            #ffffff 0%,
            #f8fafc 100%
        );

    border: 1px solid #dce5ed;

    border-radius: 10px;

    padding: 13px 16px;

    box-shadow:
        0 2px 7px rgba(30,64,90,0.05);
}

[data-testid="stMetricLabel"] {
    color: #536779;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #102a43;
    font-weight: 650;
}


/* ---------- UPDATE BUTTON ---------- */

[data-testid="stFormSubmitButton"] button {

    width: 100%;

    background-color: #0f4c81;

    color: white;

    border: none;

    border-radius: 7px;

    font-weight: 650;
}

[data-testid="stFormSubmitButton"] button:hover {

    background-color: #0b365c;

    color: white;
}


/* ---------- CHART CARDS ---------- */

[data-testid="stPlotlyChart"] {

    background-color: white;

    border: 1px solid #e1e7ef;

    border-radius: 10px;

    padding: 4px;

    box-shadow:
        0 2px 8px rgba(30,64,90,0.04);
}


/* ---------- DATA TABLE ---------- */

[data-testid="stDataFrame"] {

    border: 1px solid #dce5ed;

    border-radius: 8px;
}


/* ---------- MOBILE ---------- */

@media (max-width: 768px) {

    .block-container {
        padding-left: 0.6rem;
        padding-right: 0.6rem;
    }

    .hero {
        padding: 20px 18px;
        border-radius: 10px;
    }

    .hero-title {
        font-size: 1.7rem;
    }

    .hero-subtitle {
        font-size: 0.95rem;
    }

    .hero-description {
        font-size: 0.72rem;
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# WORKING FLUID / DESIGN CONSTANTS
# ============================================================

HE_MOLE = 37.3
XE_MOLE = 62.7

MIXTURE_M = 83.8       # g/mol

CP = 248.0             # J/kg.K
GAMMA = 1.667
R_GAS = 99.22          # J/kg.K

TARGET_POWER = 10.0    # kWe


# ============================================================
# COMPONENT PRESSURE LOSSES
# ============================================================

DP_RECUP_HP = 0.015
DP_REACTOR = 0.020
DP_RECUP_LP = 0.020
DP_COOLER = 0.019


# ============================================================
# THERMODYNAMIC MODEL
# ============================================================

def calculate_cycle(
    T1,
    T4,
    P1,
    compressor_PR,
    eta_c,
    eta_t,
    epsilon,
    eta_generator
):

    exponent = (GAMMA - 1.0) / GAMMA

    # --------------------------------------------------------
    # 1 -> 2 COMPRESSOR
    # --------------------------------------------------------

    P2 = P1 * compressor_PR

    T2s = T1 * compressor_PR ** exponent

    T2 = T1 + (T2s - T1) / eta_c


    # --------------------------------------------------------
    # 2 -> 3 HIGH-PRESSURE RECUPERATOR
    # --------------------------------------------------------

    P3 = P2 * (1.0 - DP_RECUP_HP)


    # --------------------------------------------------------
    # 3 -> 4 NUCLEAR REACTOR
    # --------------------------------------------------------

    P4 = P3 * (1.0 - DP_REACTOR)


    # --------------------------------------------------------
    # TURBINE OUTLET PRESSURE
    # --------------------------------------------------------

    P5 = P1 / (
        (1.0 - DP_RECUP_LP)
        * (1.0 - DP_COOLER)
    )

    turbine_PR = P4 / P5


    # --------------------------------------------------------
    # 4 -> 5 TURBINE
    # --------------------------------------------------------

    T5s = T4 * (P5 / P4) ** exponent

    T5 = T4 - eta_t * (T4 - T5s)


    # --------------------------------------------------------
    # RECUPERATOR
    # --------------------------------------------------------

    if T5 > T2:

        T3 = T2 + epsilon * (T5 - T2)

        T6 = T5 - (T3 - T2)

        recuperator_active = True

    else:

        T3 = T2
        T6 = T5

        recuperator_active = False


    # --------------------------------------------------------
    # 5 -> 6 LOW-PRESSURE RECUPERATOR
    # --------------------------------------------------------

    P6 = P5 * (1.0 - DP_RECUP_LP)


    # --------------------------------------------------------
    # SPECIFIC WORK
    # --------------------------------------------------------

    turbine_specific_work = CP * (T4 - T5)

    compressor_specific_work = CP * (T2 - T1)

    net_specific_work = (
        turbine_specific_work
        - compressor_specific_work
    )


    # --------------------------------------------------------
    # HEAT TRANSFER
    # --------------------------------------------------------

    reactor_specific_heat = CP * (T4 - T3)

    rejected_specific_heat = CP * (T6 - T1)


    # --------------------------------------------------------
    # THERMAL EFFICIENCY
    # --------------------------------------------------------

    if reactor_specific_heat > 0:

        thermal_efficiency = (
            net_specific_work
            / reactor_specific_heat
        )

    else:

        thermal_efficiency = 0.0


    # --------------------------------------------------------
    # MASS FLOW FOR 10 kWe
    # --------------------------------------------------------

    if net_specific_work > 0:

        mass_flow = (
            TARGET_POWER * 1000
            /
            (
                net_specific_work
                * eta_generator
            )
        )

    else:

        mass_flow = 0.0


    # --------------------------------------------------------
    # SYSTEM POWERS
    # --------------------------------------------------------

    turbine_power = (
        mass_flow
        * turbine_specific_work
        / 1000
    )

    compressor_power = (
        mass_flow
        * compressor_specific_work
        / 1000
    )

    net_shaft_power = (
        mass_flow
        * net_specific_work
        / 1000
    )

    reactor_power = (
        mass_flow
        * reactor_specific_heat
        / 1000
    )

    waste_heat = (
        mass_flow
        * rejected_specific_heat
        / 1000
    )


    return {

        "T": [
            T1,
            T2,
            T3,
            T4,
            T5,
            T6
        ],

        "P": [
            P1,
            P2,
            P3,
            P4,
            P5,
            P6
        ],

        "eta": thermal_efficiency,

        "mass_flow": mass_flow,

        "turbine_power": turbine_power,

        "compressor_power": compressor_power,

        "net_shaft_power": net_shaft_power,

        "reactor_power": reactor_power,

        "waste_heat": waste_heat,

        "net_specific_work": net_specific_work,

        "turbine_PR": turbine_PR,

        "recuperator_active": recuperator_active
    }

# ============================================================
# PROFESSIONAL HEADER - FIXED
# ============================================================

header_html = """
<div class="hero">
<div class="hero-badge">SPACE NUCLEAR POWER &nbsp;•&nbsp; CONCEPT DESIGN</div>
<div class="hero-title">Closed Brayton Cycle</div>
<div class="hero-subtitle">10 kWe He–Xe Power Conversion System</div>
<div class="hero-description">Interactive Thermodynamic Performance Analysis &nbsp;•&nbsp; Recuperated Closed-Loop Architecture &nbsp;•&nbsp; Space Power Application</div>
</div>
"""

st.markdown(
    header_html,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("Working Fluid")

    st.write("**He–Xe mixture**")

    st.write(
        "37.3% He / 62.7% Xe by mole"
    )

    st.write(
        f"M = {MIXTURE_M:.1f} g/mol"
    )

    st.write(
        f"Cp = {CP:.0f} J/kg·K"
    )

    st.write(
        f"γ = {GAMMA:.3f}"
    )

    st.write(
        f"R = {R_GAS:.2f} J/kg·K"
    )

    st.divider()

    st.header("Operating Point")

    with st.form("cycle_form"):

        T1 = st.number_input(
            "Compressor Inlet Temperature, T₁ (K)",
            min_value=200.0,
            max_value=700.0,
            value=300.0,
            step=1.0
        )

        T4 = st.number_input(
            "Turbine Inlet Temperature, T₄ (K)",
            min_value=500.0,
            max_value=1800.0,
            value=1144.0,
            step=1.0
        )

        P1 = st.number_input(
            "Low-Side Pressure, P₁ (kPa)",
            min_value=20.0,
            max_value=2000.0,
            value=163.0,
            step=1.0
        )

        compressor_PR = st.number_input(
            "Compressor Pressure Ratio",
            min_value=1.01,
            max_value=5.0,
            value=1.90,
            step=0.05
        )

        eta_c = st.number_input(
            "Compressor Efficiency",
            min_value=0.50,
            max_value=1.00,
            value=0.79,
            step=0.01
        )

        eta_t = st.number_input(
            "Turbine Efficiency",
            min_value=0.50,
            max_value=1.00,
            value=0.91,
            step=0.01
        )

        epsilon = st.number_input(
            "Recuperator Effectiveness",
            min_value=0.00,
            max_value=1.00,
            value=0.94,
            step=0.01
        )

        eta_generator = st.number_input(
            "Generator Efficiency",
            min_value=0.50,
            max_value=1.00,
            value=0.86,
            step=0.01
        )

        st.form_submit_button(
            "UPDATE ANALYSIS",
            use_container_width=True
        )


# ============================================================
# CALCULATE CURRENT OPERATING POINT
# ============================================================

results = calculate_cycle(

    T1,
    T4,
    P1,
    compressor_PR,
    eta_c,
    eta_t,
    epsilon,
    eta_generator
)


# ============================================================
# SIDEBAR ASSUMPTIONS
# ============================================================

with st.sidebar:

    st.divider()

    st.subheader(
        "Pressure Losses"
    )

    st.write(
        "HP Recuperator: **1.5%**"
    )

    st.write(
        "Reactor: **2.0%**"
    )

    st.write(
        "LP Recuperator: **2.0%**"
    )

    st.write(
        "Cooler: **1.9%**"
    )

    st.divider()

    st.subheader(
        "Quick Results"
    )

    st.write(
        f"ηₜₕ = **{results['eta']*100:.2f}%**"
    )

    st.write(
        f"ṁ = **{results['mass_flow']:.4f} kg/s**"
    )

    st.write(
        f"Q̇ reactor = **{results['reactor_power']:.2f} kW**"
    )

    st.write(
        f"Q̇ waste = **{results['waste_heat']:.2f} kW**"
    )


# ============================================================
# VALIDITY WARNING
# ============================================================

if not results["recuperator_active"]:

    st.warning(
        "Recuperator inactive at the selected operating point: "
        "turbine exhaust temperature is not greater than the "
        "compressor outlet temperature."
    )


# ============================================================
# SYSTEM PERFORMANCE
# ============================================================

st.markdown(
    '<div class="section-heading">System Performance</div>',
    unsafe_allow_html=True
)

metrics1 = st.columns(4)

metrics1[0].metric(
    "Thermal Efficiency",
    f"{results['eta']*100:.2f} %"
)

metrics1[1].metric(
    "Working-Fluid Flow",
    f"{results['mass_flow']:.4f} kg/s"
)

metrics1[2].metric(
    "Net Electrical Power",
    "10.00 kWe"
)

metrics1[3].metric(
    "Turbine Expansion Ratio",
    f"{results['turbine_PR']:.3f}"
)


metrics2 = st.columns(4)

metrics2[0].metric(
    "Turbine Power",
    f"{results['turbine_power']:.2f} kW"
)

metrics2[1].metric(
    "Compressor Power",
    f"{results['compressor_power']:.2f} kW"
)

metrics2[2].metric(
    "Reactor Heat Input",
    f"{results['reactor_power']:.2f} kW"
)

metrics2[3].metric(
    "Heat Rejection",
    f"{results['waste_heat']:.2f} kW"
)


# ============================================================
# THERMODYNAMIC ANALYSIS
# ============================================================

st.markdown(
    '<div class="section-heading">Thermodynamic Analysis</div>',
    unsafe_allow_html=True
)

cycle_column, graph_column = st.columns(
    [1.05, 1.15],
    gap="large"
)


# ============================================================
# CYCLE ARCHITECTURE
# ============================================================

with cycle_column:

    st.markdown(
        "### Cycle Architecture"
    )

    fig = go.Figure()


    # --------------------------------------------------------
    # FLOW PATH
    # --------------------------------------------------------

    flow_segments = [

        ([1.4, 1.4], [2.0, 5.7]),

        ([1.4, 3.3], [5.7, 7.8]),

        ([3.3, 6.7], [7.8, 7.8]),

        ([6.7, 8.6], [7.8, 5.7]),

        ([8.6, 8.6], [5.7, 2.0]),

        ([8.6, 6.2], [2.0, 1.2]),

        ([6.2, 3.8], [1.2, 1.2]),

        ([3.8, 1.4], [1.2, 2.0])
    ]

    for xs, ys in flow_segments:

        fig.add_trace(

            go.Scatter(

                x=xs,
                y=ys,

                mode="lines",

                line=dict(
                    color="#1f2937",
                    width=4
                ),

                hoverinfo="skip",

                showlegend=False
            )
        )


    # --------------------------------------------------------
    # COMPRESSOR
    # --------------------------------------------------------

    fig.add_shape(

        type="path",

        path=(
            "M 0.75 2.9 "
            "L 2.05 3.45 "
            "L 2.05 5.0 "
            "L 0.75 5.55 Z"
        ),

        fillcolor="#64b5d9",

        line=dict(
            color="#172033",
            width=2
        )
    )

    fig.add_annotation(

        x=1.4,
        y=4.2,

        text="<b>COMPRESSOR</b>",

        showarrow=False,

        font=dict(
            size=11,
            color="#172033"
        )
    )


    # --------------------------------------------------------
    # TURBINE
    # --------------------------------------------------------

    fig.add_shape(

        type="path",

        path=(
            "M 7.95 3.45 "
            "L 9.25 2.9 "
            "L 9.25 5.55 "
            "L 7.95 5.0 Z"
        ),

        fillcolor="#f5a000",

        line=dict(
            color="#172033",
            width=2
        )
    )

    fig.add_annotation(

        x=8.6,
        y=4.2,

        text="<b>TURBINE</b>",

        showarrow=False,

        font=dict(
            size=11,
            color="#172033"
        )
    )


    # --------------------------------------------------------
    # REACTOR
    # --------------------------------------------------------

    fig.add_shape(

        type="rect",

        x0=4.0,
        x1=6.0,

        y0=7.1,
        y1=8.5,

        fillcolor="#f8766d",

        line=dict(
            color="#172033",
            width=2
        )
    )

    fig.add_annotation(

        x=5,
        y=7.8,

        text="<b>NUCLEAR<br>REACTOR</b>",

        showarrow=False,

        font=dict(
            size=12,
            color="#172033"
        )
    )

    fig.add_annotation(

        x=5,
        y=9.15,

        text="<b>Q̇ reactor</b><br>↓",

        showarrow=False,

        font=dict(
            size=13,
            color="#334155"
        )
    )


    # --------------------------------------------------------
    # RADIATOR
    # --------------------------------------------------------

    fig.add_shape(

        type="rect",

        x0=4.0,
        x1=6.0,

        y0=0.65,
        y1=1.8,

        fillcolor="#c9f1f4",

        line=dict(
            color="#172033",
            width=2
        )
    )

    fig.add_annotation(

        x=5,
        y=1.22,

        text="<b>RADIATOR /<br>COOLER</b>",

        showarrow=False,

        font=dict(
            size=11,
            color="#172033"
        )
    )

    fig.add_annotation(

        x=5,
        y=0.1,

        text="↓<br><b>Q̇ waste</b>",

        showarrow=False,

        font=dict(
            size=12,
            color="#334155"
        )
    )


    # --------------------------------------------------------
    # RECUPERATOR LABELS
    # --------------------------------------------------------

    fig.add_annotation(

        x=2.4,
        y=6.55,

        text="<b>RECUPERATOR<br>COLD SIDE</b>",

        showarrow=False,

        font=dict(
            size=9,
            color="#334155"
        )
    )

    fig.add_annotation(

        x=7.4,
        y=2.8,

        text="<b>RECUPERATOR<br>HOT SIDE</b>",

        showarrow=False,

        font=dict(
            size=9,
            color="#334155"
        )
    )


    # --------------------------------------------------------
    # STATE POINTS
    # --------------------------------------------------------

    state_positions = [

        (1.4, 2.0),

        (1.4, 5.7),

        (3.3, 7.8),

        (6.7, 7.8),

        (8.6, 5.7),

        (8.6, 2.0)
    ]

    state_colors = [

        "#168aad",

        "#f77f00",

        "#2a9d3f",

        "#d62828",

        "#7b4fa3",

        "#9c6644"
    ]

    label_positions = [

        (1.75, 1.45),

        (1.0, 6.35),

        (2.75, 8.55),

        (7.25, 8.55),

        (9.05, 6.35),

        (9.05, 1.45)
    ]


    for i in range(6):

        x, y = state_positions[i]

        fig.add_trace(

            go.Scatter(

                x=[x],
                y=[y],

                mode="markers+text",

                marker=dict(

                    size=30,

                    color=state_colors[i],

                    line=dict(
                        color="white",
                        width=2
                    )
                ),

                text=[str(i + 1)],

                textfont=dict(
                    color="white",
                    size=13
                ),

                textposition="middle center",

                hovertemplate=(

                    f"<b>State {i+1}</b><br>"

                    f"T = {results['T'][i]:.2f} K<br>"

                    f"P = {results['P'][i]:.2f} kPa"

                    "<extra></extra>"
                ),

                showlegend=False
            )
        )

        lx, ly = label_positions[i]

        fig.add_annotation(

            x=lx,
            y=ly,

            text=(

                f"<b>State {i+1}</b><br>"

                f"T = {results['T'][i]:.1f} K<br>"

                f"P = {results['P'][i]:.1f} kPa"
            ),

            showarrow=False,

            bgcolor="white",

            bordercolor="#cbd5e1",

            borderwidth=1,

            borderpad=5,

            font=dict(
                size=9,
                color="#172033"
            )
        )


    fig.update_xaxes(
        visible=False,
        range=[0, 10]
    )

    fig.update_yaxes(
        visible=False,
        range=[-0.25, 10]
    )

    fig.update_layout(

        template="plotly_white",

        height=620,

        paper_bgcolor="white",

        plot_bgcolor="white",

        margin=dict(
            l=10,
            r=10,
            t=10,
            b=10
        ),

        showlegend=False
    )

    st.plotly_chart(

        fig,

        use_container_width=True,

        config={
            "displayModeBar": False
        }
    )


# ============================================================
# PARAMETRIC PERFORMANCE
# ============================================================

with graph_column:

    st.markdown(
        "### Parametric Performance"
    )


    # ========================================================
    # GRAPH 1
    # PRESSURE RATIO VS EFFICIENCY
    # ========================================================

    pressure_ratios = np.linspace(
        1.10,
        3.50,
        80
    )

    efficiency_PR = []


    for pr in pressure_ratios:

        temp = calculate_cycle(

            T1,
            T4,
            P1,
            pr,
            eta_c,
            eta_t,
            epsilon,
            eta_generator
        )

        efficiency_PR.append(
            temp["eta"] * 100
        )


    graph1 = go.Figure()


    graph1.add_trace(

        go.Scatter(

            x=pressure_ratios,

            y=efficiency_PR,

            mode="lines",

            line=dict(
                width=3,
                color="#1479a8"
            ),

            name="Cycle efficiency"
        )
    )


    graph1.add_trace(

        go.Scatter(

            x=[compressor_PR],

            y=[results["eta"] * 100],

            mode="markers",

            marker=dict(
                size=11,
                color="#ef5b3f"
            ),

            name="Design point"
        )
    )


    graph1.update_layout(

        template="plotly_white",

        title={
            "text":
                "Pressure Ratio vs Thermal Efficiency",

            "x": 0.5
        },

        xaxis_title=
            "Compressor Pressure Ratio",

        yaxis_title=
            "Thermal Efficiency (%)",

        height=260,

        margin=dict(
            l=55,
            r=15,
            t=45,
            b=45
        ),

        font=dict(
            family="Segoe UI",
            size=10,
            color="#334155"
        ),

        title_font=dict(
            size=13,
            color="#102a43"
        ),

        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),

        hovermode="x unified"
    )


    st.plotly_chart(

        graph1,

        use_container_width=True,

        config={
            "displayModeBar": False
        }
    )


    # ========================================================
    # GRAPH 2
    # TURBINE INLET TEMPERATURE VS NET WORK
    # ========================================================

    turbine_temperatures = np.linspace(
        850,
        1400,
        80
    )

    specific_work = []


    for temperature in turbine_temperatures:

        temp = calculate_cycle(

            T1,
            temperature,
            P1,
            compressor_PR,
            eta_c,
            eta_t,
            epsilon,
            eta_generator
        )

        specific_work.append(
            temp["net_specific_work"] / 1000
        )


    graph2 = go.Figure()


    graph2.add_trace(

        go.Scatter(

            x=turbine_temperatures,

            y=specific_work,

            mode="lines",

            line=dict(
                width=3,
                color="#1479a8"
            ),

            name="Net specific work"
        )
    )


    graph2.add_trace(

        go.Scatter(

            x=[T4],

            y=[
                results["net_specific_work"]
                / 1000
            ],

            mode="markers",

            marker=dict(
                size=11,
                color="#ef5b3f"
            ),

            name="Design point"
        )
    )


    graph2.update_layout(

        template="plotly_white",

        title={
            "text":
                "Turbine Inlet Temperature vs Net Specific Work",

            "x": 0.5
        },

        xaxis_title=
            "Turbine Inlet Temperature (K)",

        yaxis_title=
            "Net Specific Work (kJ/kg)",

        height=260,

        margin=dict(
            l=55,
            r=15,
            t=45,
            b=45
        ),

        font=dict(
            family="Segoe UI",
            size=10,
            color="#334155"
        ),

        title_font=dict(
            size=13,
            color="#102a43"
        ),

        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),

        hovermode="x unified"
    )


    st.plotly_chart(

        graph2,

        use_container_width=True,

        config={
            "displayModeBar": False
        }
    )


    # ========================================================
    # GRAPH 3
    # RECUPERATOR EFFECTIVENESS VS EFFICIENCY
    # ========================================================

    recuperator_values = np.linspace(
        0.60,
        0.99,
        80
    )

    efficiency_recuperator = []


    for effectiveness in recuperator_values:

        temp = calculate_cycle(

            T1,
            T4,
            P1,
            compressor_PR,
            eta_c,
            eta_t,
            effectiveness,
            eta_generator
        )

        efficiency_recuperator.append(
            temp["eta"] * 100
        )


    graph3 = go.Figure()


    graph3.add_trace(

        go.Scatter(

            x=recuperator_values,

            y=efficiency_recuperator,

            mode="lines",

            line=dict(
                width=3,
                color="#1479a8"
            ),

            name="Cycle efficiency"
        )
    )


    graph3.add_trace(

        go.Scatter(

            x=[epsilon],

            y=[results["eta"] * 100],

            mode="markers",

            marker=dict(
                size=11,
                color="#ef5b3f"
            ),

            name="Design point"
        )
    )


    graph3.update_layout(

        template="plotly_white",

        title={
            "text":
                "Recuperator Effectiveness vs Thermal Efficiency",

            "x": 0.5
        },

        xaxis_title=
            "Recuperator Effectiveness",

        yaxis_title=
            "Thermal Efficiency (%)",

        height=260,

        margin=dict(
            l=55,
            r=15,
            t=45,
            b=45
        ),

        font=dict(
            family="Segoe UI",
            size=10,
            color="#334155"
        ),

        title_font=dict(
            size=13,
            color="#102a43"
        ),

        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),

        hovermode="x unified"
    )


    st.plotly_chart(

        graph3,

        use_container_width=True,

        config={
            "displayModeBar": False
        }
    )


# ============================================================
# THERMODYNAMIC STATE POINTS
# ============================================================

st.markdown(
    '<div class="section-heading">Thermodynamic State Points</div>',
    unsafe_allow_html=True
)


state_names = [

    "Compressor inlet",

    "Compressor outlet",

    "Recuperator cold-side outlet",

    "Turbine inlet",

    "Turbine outlet",

    "Recuperator hot-side outlet"
]


state_table = pd.DataFrame({

    "State": [
        1, 2, 3, 4, 5, 6
    ],

    "Location":
        state_names,

    "Temperature (K)": [

        round(value, 2)

        for value
        in results["T"]
    ],

    "Pressure (kPa)": [

        round(value, 2)

        for value
        in results["P"]
    ]
})


st.dataframe(

    state_table,

    use_container_width=True,

    hide_index=True
)


# ============================================================
# DESIGN BASIS
# ============================================================

with st.expander(
    "Design Basis & Model Assumptions"
):

    st.markdown(
        """
### Selected Baseline

| Parameter | Value |
|---|---:|
| Working fluid | 37.3% He / 62.7% Xe |
| Molecular mass | 83.8 g/mol |
| Cp | 248 J/kg·K |
| Gamma | 1.667 |
| Gas constant | 99.22 J/kg·K |
| Compressor inlet temperature | 300 K |
| Turbine inlet temperature | 1144 K |
| Low-side pressure | 163 kPa |
| Compressor pressure ratio | 1.90 |
| Compressor efficiency | 0.79 |
| Turbine efficiency | 0.91 |
| Recuperator effectiveness | 0.94 |
| Generator efficiency | 0.86 |
| Net electrical output | 10 kWe |

### Component Pressure Losses

| Component | Pressure loss |
|---|---:|
| HP recuperator | 1.5% |
| Reactor | 2.0% |
| LP recuperator | 2.0% |
| Cooler | 1.9% |

The low-side pressure, compressor pressure ratio and
component pressure-loss allocation are concept-design
assumptions and may be updated as the design matures.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Closed Brayton Cycle • Space Nuclear Power Concept Design • "
    "10 kWe He–Xe Power Conversion System • Python Simulation"
)