import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from scipy.stats import rankdata
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Survival Outcome Prediction Post-HCT", layout="wide")

# ── Configuration ────────────────────────────────────────────────────────────
COLOR = '#A2574F'

HLA_COLUMNS = [
    'hla_match_a_low', 'hla_match_a_high',
    'hla_match_b_low', 'hla_match_b_high',
    'hla_match_c_low', 'hla_match_c_high',
    'hla_match_dqb1_low', 'hla_match_dqb1_high',
    'hla_match_drb1_low', 'hla_match_drb1_high',
    'hla_nmdp_6',
    'hla_low_res_6', 'hla_high_res_6',
    'hla_low_res_8', 'hla_high_res_8',
    'hla_low_res_10', 'hla_high_res_10',
]

NUM_COLS = [
    'hla_high_res_8', 'hla_low_res_8', 'hla_high_res_6', 'hla_low_res_6',
    'hla_high_res_10', 'hla_low_res_10', 'hla_match_dqb1_high', 'hla_match_dqb1_low',
    'hla_match_drb1_high', 'hla_match_drb1_low', 'hla_nmdp_6', 'year_hct',
    'hla_match_a_high', 'hla_match_a_low', 'hla_match_b_high', 'hla_match_b_low',
    'hla_match_c_high', 'hla_match_c_low', 'donor_age', 'age_at_hct',
    'comorbidity_score', 'karnofsky_score', 'efs', 'efs_time',
]

CAT_COLS_LIST = [
    'dri_score', 'psych_disturb', 'cyto_score', 'diabetes', 'tbi_status',
    'arrhythmia', 'graft_type', 'vent_hist', 'renal_issue', 'pulm_severe',
    'prim_disease_hct', 'cmv_status', 'tce_imm_match', 'rituximab', 'prod_type',
    'cyto_score_detail', 'conditioning_intensity', 'ethnicity', 'obesity',
    'mrd_hct', 'in_vivo_tcd', 'tce_match', 'hepatic_severe', 'prior_tumor',
    'peptic_ulcer', 'gvhd_proph', 'rheum_issue', 'sex_match',
    'race_group', 'hepatic_mild', 'tce_div_match', 'donor_related',
    'melphalan_dose', 'cardiac', 'pulm_moderate',
]

# ── Model weights from the ensemble ─────────────────────────────────────────
ENSEMBLE_WEIGHTS = [1.0, 1.0, 8.0, 4.0, 8.0, 4.0, 6.0, 6.0]
MODEL_NAMES = [
    'CatBoost (Cox Target)', 'LightGBM (Cox Target)',
    'CatBoost (KM Target)', 'LightGBM (KM Target)',
    'CatBoost (NA Target)', 'LightGBM (NA Target)',
    'CatBoost (Cox Loss #1)', 'CatBoost (Cox Loss #2)',
]

MODEL_SCORES = {
    'CatBoost (Cox Target)': 0.6613,
    'LightGBM (Cox Target)': 0.6596,
    'CatBoost (KM Target)': 0.6751,
    'LightGBM (KM Target)': 0.6668,
    'CatBoost (NA Target)': 0.6767,
    'LightGBM (NA Target)': 0.6691,
    'CatBoost (Cox Loss #1)': 0.6708,
    'CatBoost (Cox Loss #2)': 0.6700,
}
ENSEMBLE_SCORE = 0.6805

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.header("About")
st.sidebar.markdown(
    """
    **Survival Outcome Prediction Post-HCT**

    Ranked **top 150 globally** (1,200+ participants) in the CIBMTR
    healthcare ML challenge on Kaggle.

    **Approach:**
    - Ensemble of 8 models: LightGBM + CatBoost
    - 3 survival analysis targets: Cox, Kaplan-Meier, Nelson-Aalen
    - 2 CatBoost models with native Cox loss
    - Ranked ensemble with optimized weights
    """
)

st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to:", [
    "Overview",
    "Patient Risk Predictor",
    "Feature Engineering",
    "Model Architecture",
    "Training Results",
    "Ensemble Analysis",
])

# ── Helper: Risk Score Calculation ───────────────────────────────────────────
def compute_risk_score(input_dict):
    """
    Simplified risk scoring based on key clinical factors.
    This is an illustrative scoring system, not the actual model.
    """
    score = 0.0

    # DRI score contribution
    dri_map = {'Low': 0, 'Intermediate': 1, 'High': 2, 'N/A - non-malignant indication': -1}
    score += dri_map.get(input_dict.get('dri_score', 'Intermediate'), 1) * 8

    # Age contribution (higher age = higher risk)
    age = input_dict.get('age_at_hct', 40)
    score += max(0, (age - 40)) * 0.3

    # Comorbidity score
    score += input_dict.get('comorbidity_score', 0) * 5

    # Karnofsky score (lower = worse)
    karnofsky = input_dict.get('karnofsky_score', 90)
    score += max(0, (100 - karnofsky)) * 0.2

    # HLA matching (lower match = higher risk)
    hla_low_6 = input_dict.get('hla_low_res_6', 6)
    score += max(0, (6 - hla_low_6)) * 3

    # Donor type
    if input_dict.get('donor_related', 'Unrelated') == 'Unrelated':
        score += 5

    # Graft type
    if input_dict.get('graft_type', 'Peripheral blood') == 'Bone marrow':
        score += 2

    # Conditioning intensity
    ci = input_dict.get('conditioning_intensity', 'MAC')
    if ci == 'MAC':
        score += 3
    elif ci == 'Unknown':
        score += 1

    # Comorbidities
    for cond in ['diabetes', 'renal_issue', 'pulm_severe', 'hepatic_severe', 'cardiac', 'arrhythmia']:
        if input_dict.get(cond, 'No') == 'Yes':
            score += 4

    return score


def risk_category(score):
    if score < 15:
        return "Low Risk", "#2ecc71"
    elif score < 30:
        return "Moderate Risk", "#f39c12"
    else:
        return "High Risk", "#e74c3c"


# ── Page: Overview ───────────────────────────────────────────────────────────
if page == "Overview":
    st.title("Survival Outcome Prediction Post-HCT")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Global Ranking", "Top 150 / 1,200+")
    with col2:
        st.metric("Ensemble C-Index", f"{ENSEMBLE_SCORE:.4f}")
    with col3:
        st.metric("Models in Ensemble", "8")

    st.markdown("### Problem Statement")
    st.markdown(
        """
        Predict survival outcomes after Hematopoietic Cell Transplantation (HCT) using
        patient clinical features, HLA matching data, and comorbidity indicators.

        The competition metric is the **Stratified Concordance Index (C-Index)**, which
        evaluates the ranking accuracy of survival predictions across different racial groups.
        """
    )

    st.markdown("### Approach Summary")
    approach_data = pd.DataFrame({
        "Stage": ["Target Engineering", "Target Engineering", "Target Engineering", "Target Engineering",
                   "Model Training", "Model Training", "Model Training", "Model Training",
                   "Ensemble"],
        "Component": [
            "Cox Proportional Hazards", "Kaplan-Meier Survival Function",
            "Nelson-Aalen Cumulative Hazard", "EFS Time with Event Sign",
            "CatBoost (RMSE Loss)", "LightGBM (RMSE Loss)",
            "CatBoost (Cox Loss, Depthwise)", "CatBoost (Cox Loss, Lossguide)",
            "Weighted Rank Average (8 models)"
        ],
        "C-Index": [
            0.6564, 0.9983, 0.9983, "—",
            "Per-target CV", "Per-target CV", 0.6708, 0.6700,
            f"**{ENSEMBLE_SCORE:.4f}**"
        ],
    })
    st.dataframe(approach_data, use_container_width=True, hide_index=True)

    st.markdown("### HLA Matching — Key Domain Feature")
    st.markdown(
        """
        HLA (Human Leukocyte Antigen) matching is one of the most important predictors of
        transplant success. The model incorporates:

        - **MHC Class I** (HLA-A, -B, -C): Found on all nucleated cells
        - **MHC Class II** (HLA-DR, -DQ): Found on antigen-presenting cells
        - **Match levels**: 0 = No Match, 1 = Partial Match, 2 = Full Match
        - **Resolution**: High (allele-level) vs Low (antigen-group level)
        - **Composite scores**: hla_nmdp_6, hla_low/high_res_6/8/10 (recalculated from raw values)
        """
    )

# ── Page: Patient Risk Predictor ─────────────────────────────────────────────
elif page == "Patient Risk Predictor":
    st.title("Patient Risk Prediction")
    st.markdown("Enter patient clinical data to estimate post-HCT survival risk.")

    with st.form("patient_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Demographics")
            age_at_hct = st.slider("Age at HCT", 0, 80, 40)
            donor_age = st.slider("Donor Age", 0, 80, 35)
            race_group = st.selectbox("Race Group", [
                "White", "Asian", "More than one race",
                "American Indian or Alaska Native", "Black or African American",
                "Native Hawaiian or other Pacific Islander"
            ])
            ethnicity = st.selectbox("Ethnicity", [
                "Not Hispanic or Latino", "Hispanic or Latino"
            ])
            sex_match = st.selectbox("Sex Match", ["M-M", "F-F", "M-F", "F-M"])
            donor_related = st.selectbox("Donor Related", ["Related", "Unrelated"])

        with col2:
            st.subheader("Disease & Transplant")
            dri_score = st.selectbox("DRI Score", [
                "Low", "Intermediate", "High", "N/A - non-malignant indication"
            ])
            prim_disease = st.selectbox("Primary Disease", [
                "AML", "ALL", "MDS", "MPN", "CML", "IEA", "HIS", "NHL", "OTHER"
            ])
            graft_type = st.selectbox("Graft Type", ["Peripheral blood", "Bone marrow"])
            conditioning = st.selectbox("Conditioning Intensity", [
                "MAC", "NMA", "RIC", "TBI", "Unknown"
            ])
            karnofsky = st.slider("Karnofsky Score", 10, 100, 90, step=10)
            comorbidity = st.slider("Comorbidity Score", 0.0, 10.0, 0.0, step=0.5)

        with col3:
            st.subheader("HLA Matching")
            hla_low_6 = st.slider("HLA Low Res 6 (0-6)", 0, 6, 6)
            hla_high_6 = st.slider("HLA High Res 6 (0-6)", 0, 6, 5)
            hla_low_8 = st.slider("HLA Low Res 8 (0-8)", 0, 8, 7)
            hla_high_8 = st.slider("HLA High Res 8 (0-8)", 0, 8, 7)
            hla_low_10 = st.slider("HLA Low Res 10 (0-10)", 0, 10, 9)
            hla_high_10 = st.slider("HLA High Res 10 (0-10)", 0, 10, 9)

            st.subheader("Comorbidities")
            diabetes = st.checkbox("Diabetes")
            renal = st.checkbox("Renal Issue")
            pulm_severe = st.checkbox("Pulmonary Severe")
            hepatic = st.checkbox("Hepatic Severe")
            cardiac = st.checkbox("Cardiac")

        submitted = st.form_submit_button("Predict Risk")

    if submitted:
        input_dict = {
            'age_at_hct': age_at_hct, 'dri_score': dri_score,
            'comorbidity_score': comorbidity, 'karnofsky_score': karnofsky,
            'hla_low_res_6': hla_low_6, 'donor_related': donor_related,
            'graft_type': graft_type, 'conditioning_intensity': conditioning,
            'diabetes': 'Yes' if diabetes else 'No',
            'renal_issue': 'Yes' if renal else 'No',
            'pulm_severe': 'Yes' if pulm_severe else 'No',
            'hepatic_severe': 'Yes' if hepatic else 'No',
            'cardiac': 'Yes' if cardiac else 'No',
            'arrhythmia': 'No',
        }

        score = compute_risk_score(input_dict)
        category, color = risk_category(score)

        st.markdown("---")
        result_col1, result_col2, result_col3 = st.columns(3)
        with result_col1:
            st.metric("Risk Score", f"{score:.1f}")
        with result_col2:
            st.markdown(f"<h2 style='color:{color}'>{category}</h2>", unsafe_allow_html=True)
        with result_col3:
            survival_prob = max(0.1, min(0.95, 1 - score / 80))
            st.metric("Estimated Survival Probability", f"{survival_prob:.1%}")

        st.progress(min(1.0, score / 60))

        st.info(
            "**Note**: This is a simplified illustrative scoring system. The actual model uses "
            "an ensemble of 8 gradient boosting models trained on survival analysis targets "
            "(Cox, Kaplan-Meier, Nelson-Aalen) with weighted rank averaging."
        )

# ── Page: Feature Engineering ───────────────────────────────────────────────
elif page == "Feature Engineering":
    st.title("Feature Engineering Pipeline")

    st.markdown("### HLA Sum Recalculation")
    st.markdown(
        """
        A key innovation was **recalculating HLA composite scores** from raw match values.
        The original dataset had many missing values in composite HLA columns (hla_nmdp_6,
        hla_low_res_6, etc.). By recomputing these from their constituent parts, we
        recovered valuable signal.
        """
    )

    st.code(
        """
# Recalculate HLA sums from raw values (filling missing with 0)
df = df.with_columns(
    (hla_match_a_low + hla_match_b_low + hla_match_drb1_high).alias("hla_nmdp_6"),
    (hla_match_a_low + hla_match_b_low + hla_match_drb1_low).alias("hla_low_res_6"),
    (hla_match_a_high + hla_match_b_high + hla_match_drb1_high).alias("hla_high_res_6"),
    (hla_match_a_low + hla_match_b_low + hla_match_c_low + hla_match_drb1_low).alias("hla_low_res_8"),
    (hla_match_a_high + hla_match_b_high + hla_match_c_high + hla_match_drb1_high).alias("hla_high_res_8"),
    (hla_match_a_low + hla_match_b_low + hla_match_c_low + hla_match_drb1_low + hla_match_dqb1_low).alias("hla_low_res_10"),
    (hla_match_a_high + hla_match_b_high + hla_match_c_high + hla_match_drb1_high + hla_match_dqb1_high).alias("hla_high_res_10"),
)
        """,
        language="python",
    )

    st.markdown("### Missing Value Handling")
    st.markdown(
        """
        | Column Type | Strategy | Example |
        |------------|----------|---------|
        | Numeric | Fill with -1 | `donor_age: NaN → -1` |
        | Categorical | Fill with "Unknown" | `cyto_score: NaN → "Unknown"` |
        | HLA Composites | Recalculate from components | `hla_nmdp_6 = a_low + b_low + drb1_high` |
        """
    )

    st.markdown("### Survival Analysis Target Engineering")
    st.markdown(
        """
        Three survival analysis targets were created from the event/time data using
        **out-of-fold predictions** to prevent target leakage:

        | Target | Method | C-Index | Description |
        |--------|--------|---------|-------------|
        | target1 | Cox Proportional Hazards | 0.6564 | Partial hazard ratio |
        | target2 | Kaplan-Meier | 0.9983 | Survival probability at event time |
        | target3 | Nelson-Aalen | 0.9983 | Negative cumulative hazard at event time |
        | target4 | EFS Time × Event Sign | — | `efs_time` if event, else `-efs_time` |

        Target4 is used directly with CatBoost's native Cox loss function.
        """
    )

    st.code(
        """
# Target creation (simplified)
from lifelines import CoxPHFitter, KaplanMeierFitter, NelsonAalenFitter

# Target 1: Cox PH partial hazard (OOF predictions)
cph = CoxPHFitter(penalizer=0.01)
cph.fit(train_data, duration_col='efs_time', event_col='efs')
target1 = cph.predict_partial_hazard(valid_data)

# Target 2: Kaplan-Meier survival function
kmf = KaplanMeierFitter()
kmf.fit(durations=train_efs_time, event_observed=train_efs)
target2 = kmf.survival_function_at_times(valid_efs_time)

# Target 3: Nelson-Aalen cumulative hazard (negated)
naf = NelsonAalenFitter()
naf.fit(durations=train_efs_time, event_observed=train_efs)
target3 = -naf.cumulative_hazard_at_times(valid_efs_time)

# Target 4: EFS time with event sign
target4 = efs_time.copy()
target4[efs == 0] *= -1
        """,
        language="python",
    )

# ── Page: Model Architecture ────────────────────────────────────────────────
elif page == "Model Architecture":
    st.title("Model Architecture")

    st.markdown("### 8-Model Ensemble Pipeline")

    fig = go.Figure()
    fig.add_annotation(text="Survival Targets", x=0.5, y=1, showarrow=False,
                        font=dict(size=16, color='white'),
                        bgcolor=COLOR, bordercolor=COLOR)
    targets = ["Cox (target1)", "KM (target2)", "NA (target3)", "EFS-Sign (target4)"]
    models_list = ["CatBoost", "LightGBM", "CatBoost", "LightGBM",
              "CatBoost", "LightGBM", "CatBoost (Cox)", "CatBoost (Cox)"]
    weights = ENSEMBLE_WEIGHTS

    for i, (tgt, mdl, w) in enumerate(zip(targets, models_list, weights)):
        fig.add_annotation(text=f"{mdl}<br>{tgt}<br>w={w:.0f}",
                            x=0.1 + i * 0.1, y=0.5, showarrow=False,
                            font=dict(size=10), bgcolor='#f7e6ca',
                            bordercolor=COLOR, borderwidth=1)

    fig.add_annotation(text="Weighted Rank Average", x=0.5, y=0.0, showarrow=False,
                        font=dict(size=14, color='white'),
                        bgcolor='#2F5496', bordercolor='#2F5496')

    fig.update_layout(height=300, xaxis=dict(visible=False), yaxis=dict(visible=False),
                       plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Model Hyperparameters")

    st.subheader("CatBoost (RMSE Loss)")
    st.code(
        """
ctb_params = {
    'loss_function': 'RMSE',
    'learning_rate': 0.03,
    'random_state': 42,
    'task_type': 'CPU',
    'num_trees': 6000,
    'subsample': 0.85,
    'reg_lambda': 8.0,
    'depth': 8,
    'early_stopping_rounds': 300,
}
        """,
        language="python",
    )

    st.subheader("LightGBM (RMSE Loss)")
    st.code(
        """
lgb_params = {
    'objective': 'regression',
    'min_child_samples': 32,
    'num_iterations': 6000,
    'learning_rate': 0.03,
    'extra_trees': True,
    'reg_lambda': 8.0,
    'reg_alpha': 0.1,
    'num_leaves': 64,
    'metric': 'rmse',
    'max_depth': 8,
    'max_bin': 128,
    'seed': 42,
}
        """,
        language="python",
    )

    st.subheader("CatBoost (Cox Loss)")
    st.code(
        """
# Cox Loss Model #1 (Depthwise)
cox1_params = {
    'grow_policy': 'Depthwise',
    'min_child_samples': 8,
    'loss_function': 'Cox',
    'learning_rate': 0.03,
    'num_trees': 6000,
    'subsample': 0.85,
    'reg_lambda': 8.0,
    'depth': 8,
}

# Cox Loss Model #2 (Lossguide)
cox2_params = {
    'grow_policy': 'Lossguide',
    'loss_function': 'Cox',
    'num_leaves': 32,
    # ... same learning rate / regularization
}
        """,
        language="python",
    )

    st.markdown("### Ensemble Formula")
    st.latex(r"\text{preds}_{\text{ensemble}} = \sum_{i=1}^{8} w_i \cdot \text{rankdata}(\text{preds}_i)")
    st.markdown(
        "Since the competition metric evaluates only the **order** of predictions (not magnitude), "
        "model weights need not sum to 1. The weights were optimized via grid search on OOF predictions."
    )

# ── Page: Training Results ──────────────────────────────────────────────────
elif page == "Training Results":
    st.title("Training Results")

    st.markdown("### Individual Model Performance (5-Fold CV)")

    results_df = pd.DataFrame({
        "Model": MODEL_NAMES,
        "Weight": ENSEMBLE_WEIGHTS,
        "C-Index": [MODEL_SCORES[m] for m in MODEL_NAMES],
        "Target": ["Cox", "Cox", "KM", "KM", "NA", "NA", "Cox Loss", "Cox Loss"],
        "Loss Function": ["RMSE", "RMSE", "RMSE", "RMSE", "RMSE", "RMSE", "Cox", "Cox"],
    })
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    st.markdown(f"### Ensemble C-Index: **{ENSEMBLE_SCORE:.4f}**")
    st.markdown(
        f"The ensemble improves over the best individual model "
        f"({max(MODEL_SCORES.values()):.4f}) by "
        f"**{ENSEMBLE_SCORE - max(MODEL_SCORES.values()):.4f}** "
        f"C-Index points through weighted rank averaging."
    )

    st.markdown("### Model Comparison Chart")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=MODEL_NAMES,
        y=[MODEL_SCORES[m] for m in MODEL_NAMES],
        marker_color=COLOR,
        text=[f"{MODEL_SCORES[m]:.4f}" for m in MODEL_NAMES],
        textposition='outside',
        name='Individual Model',
    ))
    fig.add_hline(y=ENSEMBLE_SCORE, line_dash="dash", line_color="#2F5496",
                   annotation_text=f"Ensemble: {ENSEMBLE_SCORE:.4f}")
    fig.update_layout(
        title="Stratified C-Index by Model",
        yaxis_title="C-Index",
        plot_bgcolor='rgba(247, 230, 202, 1)',
        paper_bgcolor='rgba(247, 230, 202, 1)',
        height=500,
        yaxis=dict(range=[0.64, 0.70]),
    )
    fig.update_xaxes(tickangle=30)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Ensemble Weight Distribution")
    fig2 = go.Figure(data=[go.Pie(
        labels=MODEL_NAMES,
        values=ENSEMBLE_WEIGHTS,
        hole=0.4,
        marker_colors=px.colors.qualitative.Set2[:8],
    )])
    fig2.update_layout(title="Ensemble Weight Allocation", height=450)
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Target Engineering Impact")
    target_scores = {
        "Cox PH (target1)": (0.6613 + 0.6596) / 2,
        "Kaplan-Meier (target2)": (0.6751 + 0.6668) / 2,
        "Nelson-Aalen (target3)": (0.6767 + 0.6691) / 2,
        "Cox Loss (target4)": (0.6708 + 0.6700) / 2,
        "Ensemble": ENSEMBLE_SCORE,
    }
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    bars = ax3.barh(list(target_scores.keys()), list(target_scores.values()),
                     color=[COLOR]*4 + ['#2F5496'])
    ax3.set_xlim(0.64, 0.69)
    ax3.set_xlabel("Mean C-Index")
    ax3.set_title("Target Engineering Impact on Performance")
    for bar, val in zip(bars, target_scores.values()):
        ax3.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                  f'{val:.4f}', va='center', fontsize=10)
    st.pyplot(fig3)

# ── Page: Ensemble Analysis ─────────────────────────────────────────────────
elif page == "Ensemble Analysis":
    st.title("Ensemble Analysis")

    st.markdown("### How the Weighted Rank Ensemble Works")
    st.markdown(
        """
        Since the competition metric (Stratified C-Index) only cares about the **relative
        ordering** of predictions, we use **rank-based averaging** instead of simple averaging.

        1. Each model produces raw predictions on the test set
        2. Predictions are converted to ranks using `scipy.stats.rankdata`
        3. Ranked predictions are combined using weighted sum:
        """
    )
    st.latex(r"\hat{y}_i = \sum_{m=1}^{8} w_m \cdot \text{rank}(\hat{y}_i^{(m)})")

    st.code(
        """
from scipy.stats import rankdata

# 8 models produce predictions
preds = [ctb1_preds, lgb1_preds, ctb2_preds, lgb2_preds,
         ctb3_preds, lgb3_preds, cox1_preds, cox2_preds]

# Rank each model's predictions
ranked_preds = np.array([rankdata(p) for p in preds])

# Weighted ensemble
weights = [1.0, 1.0, 8.0, 4.0, 8.0, 4.0, 6.0, 6.0]
ensemble_preds = np.dot(weights, ranked_preds)
        """,
        language="python",
    )

    st.markdown("### Key Design Decisions")

    decisions = pd.DataFrame({
        "Decision": [
            "Rank-based averaging over raw averaging",
            "KM/NA targets receive highest weights (8.0)",
            "Cox-loss models receive high weights (6.0)",
            "Cox-target models receive lowest weights (1.0)",
            "5-fold CV with early stopping (300 rounds)",
            "HLA sums recalculated from raw values",
        ],
        "Rationale": [
            "C-Index only evaluates ordering, not magnitude",
            "KM/NA targets produce best individual C-Index scores",
            "Native Cox loss captures survival-specific patterns",
            "Cox PH target has weakest signal (0.6564 raw C-Index)",
            "Prevent overfitting; 6000 trees with early stop",
            "Original sums had many NaN; recalc recovered signal",
        ],
    })
    st.dataframe(decisions, use_container_width=True, hide_index=True)

    st.markdown("### Competition Context")
    st.markdown(
        """
        - **Competition**: CIBMTR - Equity Post-HCT Survival Predictions
        - **Host**: Center for International Blood and Marrow Transplant Research
        - **Metric**: Stratified Concordance Index (C-Index)
        - **Participants**: 1,200+
        - **Our Ranking**: Top 150 globally
        - **Dataset**: 28,800 training samples, 58 clinical features
        """
    )
