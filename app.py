import streamlit as st
import pandas as pd
from data_loader import load_data_from_url, get_league_teams
from model import PoissonPredictor
from predictor import Predictor

st.set_page_config(page_title="Football Match Predictor", layout="wide")
st.title("⚽ Football Match Predictor (Point-in-Time Poisson Model)")
st.write("Match outcome forecasting using strictly past match data (no look-ahead bias).")

DATA_URL = "https://www.football-data.co.uk/mmz4281/2425/I1.csv"

@st.cache_data
def get_data(url):
    return load_data_from_url(url)

df_full = get_data(DATA_URL)

if df_full.empty:
    st.error("Failed to download data from football-data.co.uk.")
    st.stop()

teams = get_league_teams(df_full)

# Selection of teams
st.header("Select a Match")
col1, col2 = st.columns(2)
with col1:
    home_team = st.selectbox("Home Team", teams, index=0)
with col2:
    away_team = st.selectbox("Away Team", teams, index=1 if len(teams) > 1 else 0)

if home_team == away_team:
    st.warning("Please select two different teams.")
    st.stop()

# Compute the exact date of the considered match
match_row = df_full[(df_full['Home'] == home_team) & (df_full['Away'] == away_team)]

st.sidebar.header("Temporal Filter (Automatic)")

if not match_row.empty:
    match_date = match_row['Date'].iloc[0]
    actual_hg = match_row['HomeGoals'].iloc[0]
    actual_ag = match_row['AwayGoals'].iloc[0]
    
    # Filter only considering matches played before that date
    df_past = df_full[df_full['Date'] < match_date]
    st.sidebar.success(f"Match date detected: **{match_date.strftime('%Y-%m-%d')}**")
    st.sidebar.info(f"Training strictly on **{len(df_past)}** matches played before {match_date.strftime('%Y-%m-%d')}.")
else:
    # If the match hasn't been played yet, it considers all the available data 
    match_date = None
    df_past = df_full
    st.sidebar.info(f"Match not yet played in dataset. Training on all **{len(df_past)}** available matches.")

# Security check
past_teams = get_league_teams(df_past)

if len(df_past) < 20 or home_team not in past_teams or away_team not in past_teams:
    st.warning("Not enough prior matches played before this fixture to reliably train the model (early season match).")
else:
    if st.button("Predict Match", type="primary"):
        with st.spinner("Training model strictly on past matches..."):
            model = PoissonPredictor()
            model.fit(df_past)
            predictor = Predictor(model)

            home_lambda, away_lambda, matrix = predictor.predict_match(home_team, away_team)
            probs = predictor.get_outcome_probabilities(matrix)

        date_label = f" ({match_date.strftime('%Y-%m-%d')})" if match_date is not None else ""
        st.subheader(f"{home_team} vs {away_team}{date_label}")
        
        m1, m2 = st.columns(2)
        m1.metric(f"{home_team} Expected Goals (λ)", f"{home_lambda:.2f}")
        m2.metric(f"{away_team} Expected Goals (λ)", f"{away_lambda:.2f}")

        st.subheader("Match Outcome Probabilities (1X2)")
        p1, p2, p3 = st.columns(3)
        p1.metric(f"{home_team} Win (1)", f"{probs['Home Win']:.1%}")
        p2.metric("Draw (X)", f"{probs['Draw']:.1%}")
        p3.metric(f"{away_team} Win (2)", f"{probs['Away Win']:.1%}")

        # Show the final result inside a box
        if match_date is not None:
            with st.expander("🔍 Reveal Actual Historical Result (Backtesting)"):
                st.write(f"**Final Score:** {home_team} **{actual_hg} - {actual_ag}** {away_team}")

        st.subheader("Exact Scoreline Probability Matrix")
        matrix_df = pd.DataFrame(
            matrix, 
            index=[f"Home: {i}" for i in range(matrix.shape[0])],
            columns=[f"Away: {j}" for j in range(matrix.shape[1])]
        )
        st.dataframe(matrix_df.style.format("{:.2%}"), use_container_width=True)