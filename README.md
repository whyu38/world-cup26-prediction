# World Cup 2026 Match Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://world-cup26-prediction-whyu38.streamlit.app)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A machine learning-powered web application that predicts match scores for the FIFA World Cup 2026 using a Gradient Boosting model trained on historical World Cup data and advanced team statistics.

## Features
- **Match Score Prediction** - Predict home and away goals for any matchup
- **Team Rating System** - Custom rating based on historical performance
- **Advanced Statistics** - Compare xG, possession, shots, and defensive metrics
- **FIFA Rankings** - Real-time FIFA ranking comparison
- **Confidence Level** - Indicator showing prediction reliability
- **Interactive Visualizations** - Charts comparing team metrics
- **Indonesian Name Support** - Search teams using Indonesian names

### Model
- **Algorithm**: Gradient Boosting Regressor (scikit-learn)
- **Features**: 19 features including team ratings, FIFA ranks, xG, possession, shots, and defensive metrics
- **Training Data**: Historical World Cup matches (1930-2022) + 2026 group stage results

### Tech Stack
- **Frontend**: [Streamlit](https://streamlit.io/)
- **Backend**: Python 3.9+
- **ML Libraries**: scikit-learn, pandas, numpy
- **Visualization**: matplotlib, seaborn

## 📁 Project Structure
