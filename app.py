"""
World Cup 2026 Match Prediction App
With Advanced Offensive & Defensive Statistics
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="World Cup 2026 Predictor",
    page_icon="⚽",
    layout="wide"
)

# ==================== TEAM NAME MAPPING ====================
TEAM_NAME_MAPPING = {
    # Indonesian names -> System names
    "Korea Selatan": "Korea Republic",
    "Republik Ceko": "Czechia",
    "Ceko": "Czechia",
    "Bosnia & Herzegovina": "Bosnia-Herzegovina",
    "Bosnia dan Herzegovina": "Bosnia-Herzegovina",
    "Amerika Serikat": "United States",
    "AS": "United States",
    "Curacao": "Curaçao",
    "Pantai Gading": "Côte d'Ivoire",
    "Belanda": "Netherlands",
    "Jepang": "Japan",
    "Swedia": "Sweden",
    "Tunisia": "Tunisia",
    "Belgia": "Belgium",
    "Mesir": "Egypt",
    "Iran": "IR Iran",
    "Selandia Baru": "New Zealand",
    "Spanyol": "Spain",
    "Tanjung Verde": "Cape Verde",
    "Arab Saudi": "Saudi Arabia",
    "Uruguay": "Uruguay",
    "Prancis": "France",
    "Senegal": "Senegal",
    "Irak": "Iraq",
    "Norwegia": "Norway",
    "Argentina": "Argentina",
    "Aljazair": "Algeria",
    "Austria": "Austria",
    "Yordania": "Jordan",
    "Kolombia": "Colombia",
    "Uzbekistan": "Uzbekistan",
    "RD Kongo": "Congo DR",
    "Portugal": "Portugal",
    "Inggris": "England",
    "Kroasia": "Croatia",
    "Ghana": "Ghana",
    "Panama": "Panama",
    "Meksiko": "Mexico",
    "Afrika Selatan": "South Africa",
    "Kanada": "Canada",
    "Qatar": "Qatar",
    "Swiss": "Switzerland",
    "Brasil": "Brazil",
    "Maroko": "Morocco",
    "Haiti": "Haiti",
    "Skotlandia": "Scotland",
    "Jerman": "Germany",
    "Ekuador": "Ecuador",
    "Turki": "Türkiye",
    "Paraguay": "Paraguay",
    "Australia": "Australia",
}

# CSV names -> System names (for advanced stats)
CSV_TEAM_MAPPING = {
    "Côte d'Ivoire": "Pantai_Gading",
    "Curaçao": "Curaþao",
    "Türkiye": "Turki",
    "Korea Republic": "Republik_Korea",
    "United States": "AS",
    "Cape Verde": "Tanjung_Verde",
    "Congo DR": "RD_Kongo",
    "IR Iran": "IR_Iran",
    "Bosnia-Herzegovina": "Bosnia_dan_Herzegovina",
    "Czechia": "Ceko",
    "New Zealand": "Selandia_Baru",
    "South Africa": "Afrika_Selatan",
    "Saudi Arabia": "Arab_Saudi",
    "England": "Inggris",
    "France": "Prancis",
    "Netherlands": "Belanda",
    "Spain": "Spanyol",
    "Germany": "Jerman",
    "Brazil": "Brasil",
    "Argentina": "Argentina",
    "Portugal": "Portugal",
    "Mexico": "Meksiko",
    "Japan": "Jepang",
    "Sweden": "Swedia",
    "Norway": "Norwegia",
    "Scotland": "Skotlandia",
    "Canada": "Kanada",
    "Australia": "Australia",
    "Egypt": "Mesir",
    "Morocco": "Maroko",
    "Algeria": "Aljazair",
    "Tunisia": "Tunisia",
    "Paraguay": "Paraguay",
    "Uruguay": "Uruguay",
    "Colombia": "Kolombia",
    "Iraq": "Irak",
    "Jordan": "Yordania",
    "Qatar": "Qatar",
    "Belgium": "Belgia",
    "Croatia": "Kroasia",
    "Senegal": "Senegal",
    "Ghana": "Ghana",
    "Ecuador": "Ekuador",
    "Panama": "Panama",
    "Haiti": "Haiti",
}

# ==================== LOAD DATA ====================
@st.cache_data
def load_data():
    """Load all required datasets"""
    try:
        fifa_2022 = pd.read_csv('data/fifa_ranking_2022-10-06.csv', encoding='utf-8-sig')
        fifa_2026 = pd.read_csv('data/fifa_ranking_2026-06-08.csv', encoding='utf-8-sig')
        matches = pd.read_csv('data/matches_1930_2022.csv', encoding='utf-8-sig')
        return fifa_2022, fifa_2026, matches
    except UnicodeDecodeError:
        try:
            fifa_2022 = pd.read_csv('data/fifa_ranking_2022-10-06.csv', encoding='latin1')
            fifa_2026 = pd.read_csv('data/fifa_ranking_2026-06-08.csv', encoding='latin1')
            matches = pd.read_csv('data/matches_1930_2022.csv', encoding='latin1')
            return fifa_2022, fifa_2026, matches
        except Exception as e:
            return None, None, None
    except Exception as e:
        return None, None, None

@st.cache_data
def load_advanced_stats():
    """Load offensive and defensive statistics with proper encoding"""
    offense = None
    defense = None
    
    try:
        encodings = ['utf-8-sig', 'latin1', 'cp1252', 'iso-8859-1', 'utf-8']
        
        for encoding in encodings:
            try:
                offense = pd.read_csv('data/wc26_offense_stats_per_250626.csv', encoding=encoding)
                defense = pd.read_csv('data/wc26_defend_stats_per_250626.csv', encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
            except FileNotFoundError:
                break
        
        if offense is not None and defense is not None:
            return offense, defense
        else:
            return None, None
            
    except Exception as e:
        return None, None

@st.cache_data
def load_2026_matches():
    """Load actual 2026 match results"""
    matches_2026 = [
        ('2026-06-12', 'Mexico', 'South Africa', 2, 0, 'A'),
        ('2026-06-12', 'Korea Republic', 'Czechia', 2, 1, 'A'),
        ('2026-06-13', 'Canada', 'Bosnia-Herzegovina', 1, 1, 'B'),
        ('2026-06-13', 'United States', 'Paraguay', 4, 1, 'D'),
        ('2026-06-14', 'Qatar', 'Switzerland', 1, 1, 'B'),
        ('2026-06-14', 'Brazil', 'Morocco', 1, 1, 'C'),
        ('2026-06-14', 'Haiti', 'Scotland', 0, 1, 'C'),
        ('2026-06-14', 'Australia', 'Türkiye', 2, 0, 'D'),
        ('2026-06-15', 'Germany', 'Curaçao', 7, 1, 'E'),
        ('2026-06-15', 'Netherlands', 'Japan', 2, 2, 'F'),
        ('2026-06-15', "Côte d'Ivoire", 'Ecuador', 1, 0, 'E'),
        ('2026-06-15', 'Sweden', 'Tunisia', 5, 1, 'F'),
        ('2026-06-15', 'Spain', 'Cape Verde', 0, 0, 'H'),
        ('2026-06-16', 'Belgium', 'Egypt', 1, 1, 'G'),
        ('2026-06-16', 'Saudi Arabia', 'Uruguay', 1, 1, 'H'),
        ('2026-06-16', 'IR Iran', 'New Zealand', 2, 2, 'G'),
        ('2026-06-17', 'France', 'Senegal', 3, 1, 'I'),
        ('2026-06-17', 'Iraq', 'Norway', 1, 4, 'I'),
        ('2026-06-17', 'Argentina', 'Algeria', 3, 0, 'J'),
        ('2026-06-17', 'Austria', 'Jordan', 3, 1, 'J'),
        ('2026-06-18', 'Portugal', 'Congo DR', 1, 1, 'K'),
        ('2026-06-18', 'England', 'Croatia', 4, 2, 'L'),
        ('2026-06-18', 'Ghana', 'Panama', 1, 0, 'L'),
        ('2026-06-18', 'Uzbekistan', 'Colombia', 1, 3, 'K'),
        ('2026-06-18', 'Czechia', 'South Africa', 1, 1, 'A'),
        ('2026-06-19', 'Switzerland', 'Bosnia-Herzegovina', 4, 1, 'B'),
        ('2026-06-19', 'Canada', 'Qatar', 6, 0, 'B'),
        ('2026-06-19', 'Mexico', 'Korea Republic', 1, 0, 'A'),
        ('2026-06-20', 'United States', 'Australia', 2, 0, 'D'),
        ('2026-06-20', 'Scotland', 'Morocco', 0, 1, 'C'),
        ('2026-06-20', 'Brazil', 'Haiti', 3, 0, 'C'),
        ('2026-06-20', 'Türkiye', 'Paraguay', 0, 1, 'D'),
        ('2026-06-21', 'Netherlands', 'Sweden', 5, 1, 'F'),
        ('2026-06-21', 'Germany', "Côte d'Ivoire", 2, 1, 'E'),
        ('2026-06-21', 'Ecuador', 'Curaçao', 0, 0, 'E'),
        ('2026-06-21', 'Tunisia', 'Japan', 0, 4, 'F'),
        ('2026-06-21', 'Spain', 'Saudi Arabia', 4, 0, 'H'),
        ('2026-06-22', 'Belgium', 'IR Iran', 0, 0, 'G'),
        ('2026-06-22', 'Uruguay', 'Cape Verde', 2, 2, 'H'),
        ('2026-06-22', 'New Zealand', 'Egypt', 1, 3, 'G'),
        ('2026-06-23', 'Argentina', 'Austria', 2, 0, 'J'),
        ('2026-06-23', 'France', 'Iraq', 3, 0, 'I'),
        ('2026-06-23', 'Norway', 'Senegal', 3, 2, 'I'),
        ('2026-06-23', 'Jordan', 'Algeria', 1, 2, 'J'),
        ('2026-06-24', 'Portugal', 'Uzbekistan', 5, 0, 'K'),
        ('2026-06-24', 'England', 'Ghana', 0, 0, 'L'),
        ('2026-06-24', 'Panama', 'Croatia', 0, 1, 'L'),
        ('2026-06-24', 'Colombia', 'Congo DR', 1, 0, 'K'),
        ('2026-06-25', 'Switzerland', 'Canada', 2, 1, 'B'),
        ('2026-06-25', 'Bosnia-Herzegovina', 'Qatar', 3, 1, 'B'),
        ('2026-06-25', 'Scotland', 'Brazil', 0, 3, 'C'),
        ('2026-06-25', 'Morocco', 'Haiti', 4, 2, 'C'),
        ('2026-06-25', 'Czechia', 'Mexico', 0, 3, 'A'),
        ('2026-06-25', 'South Africa', 'Korea Republic', 1, 0, 'A'),
    ]
    
    df = pd.DataFrame(matches_2026, columns=['Date', 'home_team', 'away_team', 'home_score', 'away_score', 'group'])
    df['Year'] = 2026
    df['Round'] = 'Group Stage'
    df['is_knockout'] = 0
    
    return df

# ==================== DATA PROCESSING ====================
@st.cache_data
def clean_matches(df):
    """Clean and preprocess match data"""
    df_clean = df.copy()
    df_clean = df_clean[df_clean['home_score'].notna()]
    df_clean['home_score'] = pd.to_numeric(df_clean['home_score'], errors='coerce')
    df_clean['away_score'] = pd.to_numeric(df_clean['away_score'], errors='coerce')
    df_clean = df_clean.dropna(subset=['home_score', 'away_score'])
    df_clean['Year'] = pd.to_numeric(df_clean['Year'], errors='coerce')
    return df_clean

@st.cache_data
def extract_match_stats(df):
    """Extract match statistics"""
    df_stats = df.copy()
    df_stats['goal_diff'] = df_stats['home_score'] - df_stats['away_score']
    df_stats['total_goals'] = df_stats['home_score'] + df_stats['away_score']
    df_stats['result'] = df_stats['goal_diff'].apply(lambda x: 1 if x > 0 else (0 if x == 0 else -1))
    
    knockout_rounds = ['Final', 'Semi-finals', 'Quarter-finals', 'Round of 16',
                       'Third-place match', 'Second group stage']
    if 'Round' in df_stats.columns:
        df_stats['is_knockout'] = df_stats['Round'].apply(lambda x: 1 if x in knockout_rounds else 0)
    else:
        df_stats['is_knockout'] = 0
    
    return df_stats

@st.cache_data
def calculate_team_stats(df):
    """Calculate historical team statistics"""
    team_stats = {}
    for year in df['Year'].unique():
        year_data = df[df['Year'] == year]
        
        home_groups = year_data.groupby('home_team').agg({
            'home_score': ['sum', 'mean', 'count'],
            'away_score': ['sum', 'mean'],
            'goal_diff': 'sum'
        }).round(2)
        home_groups.columns = ['goals_scored_home', 'avg_goals_home', 'matches_home',
                               'goals_conceded_home', 'avg_conceded_home', 'goal_diff_home']
        
        away_groups = year_data.groupby('away_team').agg({
            'away_score': ['sum', 'mean', 'count'],
            'home_score': ['sum', 'mean'],
            'goal_diff': 'sum'
        }).round(2)
        away_groups.columns = ['goals_scored_away', 'avg_goals_away', 'matches_away',
                               'goals_conceded_away', 'avg_conceded_away', 'goal_diff_away']
        
        for team in set(home_groups.index) | set(away_groups.index):
            if team not in team_stats:
                team_stats[team] = {'years': [], 'stats': []}
            
            year_stats = {}
            if team in home_groups.index:
                year_stats.update({
                    'goals_scored': home_groups.loc[team, 'goals_scored_home'],
                    'avg_goals': home_groups.loc[team, 'avg_goals_home'],
                    'matches': home_groups.loc[team, 'matches_home'],
                    'goals_conceded': home_groups.loc[team, 'goals_conceded_home'],
                    'avg_conceded': home_groups.loc[team, 'avg_conceded_home'],
                    'goal_diff': home_groups.loc[team, 'goal_diff_home']
                })
            elif team in away_groups.index:
                year_stats.update({
                    'goals_scored': away_groups.loc[team, 'goals_scored_away'],
                    'avg_goals': away_groups.loc[team, 'avg_goals_away'],
                    'matches': away_groups.loc[team, 'matches_away'],
                    'goals_conceded': away_groups.loc[team, 'goals_conceded_away'],
                    'avg_conceded': away_groups.loc[team, 'avg_conceded_away'],
                    'goal_diff': away_groups.loc[team, 'goal_diff_away']
                })
            
            year_stats['year'] = year
            team_stats[team]['years'].append(year)
            team_stats[team]['stats'].append(year_stats)
    
    return team_stats

def calculate_team_rating(team, year, team_stats):
    """Calculate team rating based on historical performance"""
    if team not in team_stats:
        return 1500
    
    stats_list = team_stats[team]['stats']
    years = team_stats[team]['years']
    
    best_stats = None
    best_year_diff = float('inf')
    
    for i, y in enumerate(years):
        if y <= year:
            diff = year - y
            if diff < best_year_diff:
                best_year_diff = diff
                best_stats = stats_list[i]
    
    if best_stats is None:
        return 1500
    
    rating = 1500
    if best_stats.get('avg_goals', 0) > 0:
        rating += best_stats['avg_goals'] * 25
    if best_stats.get('avg_conceded', 0) > 0:
        rating -= best_stats['avg_conceded'] * 20
    if best_stats.get('goal_diff', 0) > 0:
        rating += best_stats['goal_diff'] * 0.8
    
    if best_stats.get('matches', 0) > 0:
        rating += min(best_stats['matches'] * 0.5, 20)
    
    return rating

# ==================== ADVANCED STATS ====================
def get_team_advanced_stats(team, offense_df, defense_df):
    """Get advanced offensive and defensive statistics for a team"""
    stats = {
        'offense_goals': 0,
        'offense_assists': 0,
        'offense_shots': 0,
        'offense_shots_on_target': 0,
        'offense_conversion_rate': 0,
        'offense_xG': 0,
        'offense_xG_efficiency': 0,
        'offense_possession': 0,
        'offense_corners': 0,
        'defense_goals_conceded': 0,
        'defense_ball_recoveries': 0,
        'defense_recovery_time': 0,
        'defense_pressures': 0,
        'defense_direct_pressures': 0,
    }
    
    if offense_df is None and defense_df is None:
        return stats
    
    # Mapping for CSV names
    team_key = team
    if team in CSV_TEAM_MAPPING:
        team_key = CSV_TEAM_MAPPING[team]
    
    # Clean team name
    team_clean = team_key.replace(' ', '_').replace("'", "").replace('é', 'e').replace('è', 'e')
    team_clean = team_clean.replace('ê', 'e').replace('ç', 'c').replace('ñ', 'n')
    team_clean = team_clean.replace('ö', 'o').replace('ü', 'u').replace('ı', 'i')
    team_clean = team_clean.replace('þ', 'ç')
    
    # Process offense
    if offense_df is not None:
        try:
            team_col = None
            for col in offense_df.columns:
                if col.lower() in ['tim', 'team', 'nama', 'name', 'negara', 'country']:
                    team_col = col
                    break
            
            if team_col is None:
                team_col = offense_df.columns[0]
            
            offense_row = None
            
            # Try multiple matching methods
            matches = offense_df[offense_df[team_col] == team_key]
            if len(matches) > 0:
                offense_row = matches.iloc[0]
            else:
                matches = offense_df[offense_df[team_col] == team]
                if len(matches) > 0:
                    offense_row = matches.iloc[0]
                else:
                    matches = offense_df[offense_df[team_col].str.replace(' ', '_').str.replace("'", "").str.replace('é', 'e').str.replace('è', 'e') == team_clean]
                    if len(matches) > 0:
                        offense_row = matches.iloc[0]
                    else:
                        for idx, row in offense_df.iterrows():
                            row_team = str(row[team_col])
                            if team in row_team or row_team in team:
                                offense_row = row
                                break
                            if team_key in row_team or row_team in team_key:
                                offense_row = row
                                break
            
            if offense_row is not None:
                for col in offense_row.index:
                    try:
                        val = offense_row[col]
                        if pd.notna(val):
                            col_lower = col.lower()
                            if 'gol' in col_lower and 'kebobolan' not in col_lower and 'konversi' not in col_lower:
                                stats['offense_goals'] = float(val)
                            elif 'asis' in col_lower or 'assist' in col_lower:
                                stats['offense_assists'] = float(val)
                            elif 'upaya_ke_gawang' in col_lower or ('shots' in col_lower and 'on target' not in col_lower):
                                stats['offense_shots'] = float(val)
                            elif 'tepat_sasaran' in col_lower or 'shots_on_target' in col_lower:
                                stats['offense_shots_on_target'] = float(val)
                            elif 'konversi' in col_lower or 'conversion_rate' in col_lower:
                                stats['offense_conversion_rate'] = float(val)
                            elif 'xg' in col_lower and 'efisiensi' not in col_lower:
                                stats['offense_xG'] = float(val)
                            elif 'efisiensi' in col_lower or 'efficiency' in col_lower:
                                stats['offense_xG_efficiency'] = float(val)
                            elif 'penguasaan' in col_lower or 'possession' in col_lower:
                                stats['offense_possession'] = float(val)
                            elif 'pojok' in col_lower or 'corners' in col_lower:
                                stats['offense_corners'] = float(val)
                    except:
                        pass
        except:
            pass
    
    # Process defense
    if defense_df is not None:
        try:
            team_col = None
            for col in defense_df.columns:
                if col.lower() in ['tim', 'team', 'nama', 'name', 'negara', 'country']:
                    team_col = col
                    break
            
            if team_col is None:
                team_col = defense_df.columns[0]
            
            defense_row = None
            
            matches = defense_df[defense_df[team_col] == team_key]
            if len(matches) > 0:
                defense_row = matches.iloc[0]
            else:
                matches = defense_df[defense_df[team_col] == team]
                if len(matches) > 0:
                    defense_row = matches.iloc[0]
                else:
                    matches = defense_df[defense_df[team_col].str.replace(' ', '_').str.replace("'", "").str.replace('é', 'e').str.replace('è', 'e') == team_clean]
                    if len(matches) > 0:
                        defense_row = matches.iloc[0]
                    else:
                        for idx, row in defense_df.iterrows():
                            row_team = str(row[team_col])
                            if team in row_team or row_team in team:
                                defense_row = row
                                break
                            if team_key in row_team or row_team in team_key:
                                defense_row = row
                                break
            
            if defense_row is not None:
                for col in defense_row.index:
                    try:
                        val = defense_row[col]
                        if pd.notna(val):
                            col_lower = col.lower()
                            if 'kebobolan' in col_lower or 'conceded' in col_lower:
                                stats['defense_goals_conceded'] = float(val)
                            elif 'peralihan' in col_lower or 'recoveries' in col_lower:
                                stats['defense_ball_recoveries'] = float(val)
                            elif 'waktu' in col_lower or 'recovery_time' in col_lower:
                                stats['defense_recovery_time'] = float(val)
                            elif 'tekanan' in col_lower and 'langsung' not in col_lower:
                                stats['defense_pressures'] = float(val)
                            elif 'langsung' in col_lower or 'direct' in col_lower:
                                stats['defense_direct_pressures'] = float(val)
                    except:
                        pass
        except:
            pass
    
    return stats

@st.cache_data
def prepare_training_data(df, team_stats, fifa_rankings, offense_df, defense_df):
    """Prepare training dataset with advanced stats"""
    data = []
    for idx, row in df.iterrows():
        home_team = row['home_team']
        away_team = row['away_team']
        year = row['Year']
        
        home_rating = calculate_team_rating(home_team, year, team_stats)
        away_rating = calculate_team_rating(away_team, year, team_stats)
        
        home_adv_stats = get_team_advanced_stats(home_team, offense_df, defense_df)
        away_adv_stats = get_team_advanced_stats(away_team, offense_df, defense_df)
        
        home_rank = None
        away_rank = None
        
        if year in fifa_rankings['Year'].values:
            year_rank = fifa_rankings[fifa_rankings['Year'] == year]
            home_rank_data = year_rank[year_rank['team'] == home_team]
            away_rank_data = year_rank[year_rank['team'] == away_team]
            
            if len(home_rank_data) > 0:
                home_rank = home_rank_data['rank'].values[0]
            if len(away_rank_data) > 0:
                away_rank = away_rank_data['rank'].values[0]
        
        features = {
            'home_rating': home_rating,
            'away_rating': away_rating,
            'rating_diff': home_rating - away_rating,
            'home_rank': home_rank if home_rank else 100,
            'away_rank': away_rank if away_rank else 100,
            'rank_diff': (home_rank if home_rank else 100) - (away_rank if away_rank else 100),
            'is_knockout': row.get('is_knockout', 0),
            'home_xG': home_adv_stats.get('offense_xG', 0),
            'away_xG': away_adv_stats.get('offense_xG', 0),
            'home_conversion': home_adv_stats.get('offense_conversion_rate', 0),
            'away_conversion': away_adv_stats.get('offense_conversion_rate', 0),
            'home_shots': home_adv_stats.get('offense_shots', 0),
            'away_shots': away_adv_stats.get('offense_shots', 0),
            'home_possession': home_adv_stats.get('offense_possession', 0),
            'away_possession': away_adv_stats.get('offense_possession', 0),
            'home_pressures': home_adv_stats.get('defense_pressures', 0),
            'away_pressures': away_adv_stats.get('defense_pressures', 0),
            'home_recoveries': home_adv_stats.get('defense_ball_recoveries', 0),
            'away_recoveries': away_adv_stats.get('defense_ball_recoveries', 0),
            'home_goals_conceded': home_adv_stats.get('defense_goals_conceded', 0),
            'away_goals_conceded': away_adv_stats.get('defense_goals_conceded', 0),
            'home_score': row['home_score'],
            'away_score': row['away_score']
        }
        data.append(features)
    
    return pd.DataFrame(data)

# ==================== TRAIN MODEL ====================
@st.cache_resource
def train_model():
    """Train the Gradient Boosting model with advanced stats"""
    fifa_2022, fifa_2026, matches = load_data()
    if fifa_2022 is None:
        return None, None, None, None
    
    offense_df, defense_df = load_advanced_stats()
    matches_2026 = load_2026_matches()
    
    matches_clean = clean_matches(matches)
    matches_2026_clean = clean_matches(matches_2026)
    
    all_matches = pd.concat([matches_clean, matches_2026_clean], ignore_index=True)
    matches_stats = extract_match_stats(all_matches)
    
    team_stats = calculate_team_stats(matches_stats)
    
    fifa_rankings_combined = pd.concat([
        fifa_2022.assign(Year=2022),
        fifa_2026.assign(Year=2026)
    ], ignore_index=True)
    
    train_data = prepare_training_data(matches_stats, team_stats, fifa_rankings_combined, offense_df, defense_df)
    
    feature_cols = ['home_rating', 'away_rating', 'rating_diff',
                    'home_rank', 'away_rank', 'rank_diff', 'is_knockout',
                    'home_xG', 'away_xG', 'home_conversion', 'away_conversion',
                    'home_shots', 'away_shots', 'home_possession', 'away_possession',
                    'home_pressures', 'away_pressures', 'home_recoveries', 'away_recoveries']
    
    X = train_data[feature_cols]
    y_home = train_data['home_score']
    y_away = train_data['away_score']
    
    X_train, X_test, y_home_train, y_home_test, y_away_train, y_away_test = train_test_split(
        X, y_home, y_away, test_size=0.2, random_state=42
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model_home = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.08,
        max_depth=6,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42
    )
    model_away = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.08,
        max_depth=6,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42
    )
    
    model_home.fit(X_train_scaled, y_home_train)
    model_away.fit(X_train_scaled, y_away_train)
    
    y_home_pred = model_home.predict(X_test_scaled)
    y_away_pred = model_away.predict(X_test_scaled)
    
    home_mae = mean_absolute_error(y_home_test, y_home_pred)
    away_mae = mean_absolute_error(y_away_test, y_away_pred)
    home_r2 = r2_score(y_home_test, y_home_pred)
    away_r2 = r2_score(y_away_test, y_away_pred)
    
    home_importance = model_home.feature_importances_
    away_importance = model_away.feature_importances_
    
    return model_home, model_away, scaler, {
        'home_mae': home_mae,
        'away_mae': away_mae,
        'home_r2': home_r2,
        'away_r2': away_r2,
        'team_stats': team_stats,
        'fifa_2026': fifa_2026,
        'feature_names': feature_cols,
        'home_importance': home_importance,
        'away_importance': away_importance,
        'train_data': train_data,
        'matches_2026': matches_2026_clean,
        'offense_df': offense_df,
        'defense_df': defense_df
    }

# ==================== FIND TEAM ====================
def find_team(team_name, available_teams):
    """Find team in available teams list with improved matching"""
    if pd.isna(team_name) or team_name is None:
        return None
    
    team_name = str(team_name).strip()
    
    # 1. Check Indonesian name mapping
    if team_name in TEAM_NAME_MAPPING:
        mapped = TEAM_NAME_MAPPING[team_name]
        if mapped in available_teams:
            return mapped
    
    # 2. Direct check
    if team_name in available_teams:
        return team_name
    
    # 3. Lowercase check
    for avail_team in available_teams:
        if avail_team.lower() == team_name.lower():
            return avail_team
    
    # 4. Partial match
    for avail_team in available_teams:
        if team_name.lower() in avail_team.lower() or avail_team.lower() in team_name.lower():
            return avail_team
    
    return None

# ==================== PREDICT ====================
def predict_match(home_team, away_team, model_home, model_away, scaler, model_info):
    """Predict match score with advanced stats"""
    available_teams = sorted(list(model_info['team_stats'].keys()))
    
    home_found = find_team(home_team, available_teams)
    away_found = find_team(away_team, available_teams)
    
    if home_found is None:
        return {'error': f"Team '{home_team}' not found"}
    if away_found is None:
        return {'error': f"Team '{away_team}' not found"}
    if home_found == away_found:
        return {'error': "Home team and away team cannot be the same"}
    
    # Calculate ratings
    home_rating = calculate_team_rating(home_found, 2026, model_info['team_stats'])
    away_rating = calculate_team_rating(away_found, 2026, model_info['team_stats'])
    
    # Get advanced stats
    home_adv = get_team_advanced_stats(home_found, model_info['offense_df'], model_info['defense_df'])
    away_adv = get_team_advanced_stats(away_found, model_info['offense_df'], model_info['defense_df'])
    
    # Get FIFA rankings
    home_rank = None
    away_rank = None
    home_points = None
    away_points = None
    
    home_rank_data = model_info['fifa_2026'][model_info['fifa_2026']['team'] == home_found]
    away_rank_data = model_info['fifa_2026'][model_info['fifa_2026']['team'] == away_found]
    
    if len(home_rank_data) > 0:
        home_rank = home_rank_data['rank'].values[0]
        if 'points' in home_rank_data.columns:
            home_points = home_rank_data['points'].values[0]
    if len(away_rank_data) > 0:
        away_rank = away_rank_data['rank'].values[0]
        if 'points' in away_rank_data.columns:
            away_points = away_rank_data['points'].values[0]
    
    home_rank = home_rank if home_rank else 100
    away_rank = away_rank if away_rank else 100
    
    # Home advantage
    home_advantage = 15
    home_rating_with_advantage = home_rating + home_advantage
    
    features = np.array([[
        home_rating_with_advantage, 
        away_rating, 
        home_rating_with_advantage - away_rating,
        home_rank, 
        away_rank, 
        home_rank - away_rank, 
        0,
        home_adv.get('offense_xG', 0),
        away_adv.get('offense_xG', 0),
        home_adv.get('offense_conversion_rate', 0),
        away_adv.get('offense_conversion_rate', 0),
        home_adv.get('offense_shots', 0),
        away_adv.get('offense_shots', 0),
        home_adv.get('offense_possession', 0),
        away_adv.get('offense_possession', 0),
        home_adv.get('defense_pressures', 0),
        away_adv.get('defense_pressures', 0),
        home_adv.get('defense_ball_recoveries', 0),
        away_adv.get('defense_ball_recoveries', 0),
    ]])
    
    features_scaled = scaler.transform(features)
    
    home_goals = model_home.predict(features_scaled)[0]
    away_goals = model_away.predict(features_scaled)[0]
    
    home_goals = max(0, round(home_goals))
    away_goals = max(0, round(away_goals))
    
    # Adjust based on xG efficiency
    if home_adv.get('offense_xG_efficiency', 0) > 1.5:
        home_goals += 1
    if away_adv.get('offense_xG_efficiency', 0) > 1.5:
        away_goals += 1
    
    rating_diff = home_rating - away_rating
    if rating_diff > 60:
        home_goals += 1
    elif rating_diff < -60:
        away_goals += 1
    
    if home_goals > away_goals:
        result = "Home Win"
    elif home_goals == away_goals:
        result = "Draw"
    else:
        result = "Away Win"
    
    return {
        'home_team': home_found,
        'away_team': away_found,
        'home_goals': home_goals,
        'away_goals': away_goals,
        'home_rating': home_rating,
        'away_rating': away_rating,
        'home_rank': home_rank,
        'away_rank': away_rank,
        'home_points': home_points,
        'away_points': away_points,
        'result': result,
        'rating_diff': home_rating - away_rating,
        'home_adv_stats': home_adv,
        'away_adv_stats': away_adv
    }

# ==================== MAIN APP ====================
def main():
    st.title("World Cup 2026 Match Predictor")
    st.markdown("Predict match scores for World Cup 2026 using advanced statistics")
    
    # Load and train model
    with st.spinner("Loading data and training model..."):
        model_home, model_away, scaler, model_info = train_model()
        if model_home is None:
            st.error("Failed to load data. Please ensure all CSV files are in the 'data' folder.")
            return
    
    # Display model performance (collapsed)
    with st.expander("Model Performance Metrics", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Home Goals MAE", f"{model_info['home_mae']:.3f}")
        col2.metric("Away Goals MAE", f"{model_info['away_mae']:.3f}")
        col3.metric("Home Goals R2", f"{model_info['home_r2']:.3f}")
        col4.metric("Away Goals R2", f"{model_info['away_r2']:.3f}")
        
        st.info(f"Training data: {len(model_info['train_data'])} matches (including {len(model_info['matches_2026'])} matches from 2026)")
    
    # Feature Importance
    with st.expander("Feature Importance", expanded=False):
        fig, axes = plt.subplots(1, 2, figsize=(14, 8))
        
        home_importance = model_info['home_importance']
        feature_names = model_info['feature_names']
        
        sorted_idx = np.argsort(home_importance)[-10:]
        axes[0].barh(range(10), home_importance[sorted_idx])
        axes[0].set_yticks(range(10))
        axes[0].set_yticklabels([feature_names[i] for i in sorted_idx])
        axes[0].set_title('Top 10 Features - Home Goals')
        axes[0].set_xlabel('Importance')
        
        away_importance = model_info['away_importance']
        sorted_idx = np.argsort(away_importance)[-10:]
        axes[1].barh(range(10), away_importance[sorted_idx])
        axes[1].set_yticks(range(10))
        axes[1].set_yticklabels([feature_names[i] for i in sorted_idx])
        axes[1].set_title('Top 10 Features - Away Goals')
        axes[1].set_xlabel('Importance')
        
        plt.tight_layout()
        st.pyplot(fig)
    
    # Available teams
    available_teams = sorted(list(model_info['team_stats'].keys()))
    
    # Prediction interface
    st.subheader("Match Prediction")
    
    # Show available teams
    with st.expander("Available Teams", expanded=False):
        st.write("Use English or Indonesian team names:")
        col1, col2 = st.columns(2)
        mid = len(available_teams) // 2
        col1.write("\n".join(available_teams[:mid]))
        col2.write("\n".join(available_teams[mid:]))
    
    col1, col2 = st.columns(2)
    
    with col1:
        home_team = st.selectbox(
            "Home Team",
            options=available_teams,
            help="Select the home team"
        )
    
    with col2:
        away_team = st.selectbox(
            "Away Team",
            options=available_teams,
            help="Select the away team"
        )
    
    if st.button("Predict", type="primary"):
        if home_team == away_team:
            st.warning("Home team and away team cannot be the same")
        else:
            result = predict_match(home_team, away_team, model_home, model_away, scaler, model_info)
            
            if 'error' in result:
                st.error(result['error'])
            else:
                # Display prediction results
                st.subheader("Prediction Results")
                
                # Score display
                col1, col2, col3 = st.columns([2, 1, 2])
                with col1:
                    st.markdown(f"### {result['home_team']}")
                    st.markdown(f"## {result['home_goals']}")
                    st.markdown(f"FIFA Rank: #{result['home_rank']}")
                    st.markdown(f"Rating: {result['home_rating']:.1f}")
                    
                with col2:
                    st.markdown("### VS")
                    result_color = "green" if result['result'] == "Home Win" else ("orange" if result['result'] == "Draw" else "red")
                    st.markdown(f"### :{result_color}[{result['result']}]")
                    
                with col3:
                    st.markdown(f"### {result['away_team']}")
                    st.markdown(f"## {result['away_goals']}")
                    st.markdown(f"FIFA Rank: #{result['away_rank']}")
                    st.markdown(f"Rating: {result['away_rating']:.1f}")
                
                # Advanced Stats Display
                st.subheader("Advanced Statistics Comparison")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"**{result['home_team']}**")
                    st.write(f"- xG: {result['home_adv_stats'].get('offense_xG', 0):.2f}")
                    st.write(f"- Conversion Rate: {result['home_adv_stats'].get('offense_conversion_rate', 0):.1f}%")
                    st.write(f"- Shots: {result['home_adv_stats'].get('offense_shots', 0)}")
                    st.write(f"- Possession: {result['home_adv_stats'].get('offense_possession', 0):.1f}%")
                    st.write(f"- Pressures: {result['home_adv_stats'].get('defense_pressures', 0)}")
                    st.write(f"- Ball Recoveries: {result['home_adv_stats'].get('defense_ball_recoveries', 0)}")
                
                with col2:
                    st.markdown(f"**{result['away_team']}**")
                    st.write(f"- xG: {result['away_adv_stats'].get('offense_xG', 0):.2f}")
                    st.write(f"- Conversion Rate: {result['away_adv_stats'].get('offense_conversion_rate', 0):.1f}%")
                    st.write(f"- Shots: {result['away_adv_stats'].get('offense_shots', 0)}")
                    st.write(f"- Possession: {result['away_adv_stats'].get('offense_possession', 0):.1f}%")
                    st.write(f"- Pressures: {result['away_adv_stats'].get('defense_pressures', 0)}")
                    st.write(f"- Ball Recoveries: {result['away_adv_stats'].get('defense_ball_recoveries', 0)}")
                
                # Confidence indicator
                rating_diff = abs(result['rating_diff'])
                if rating_diff > 100:
                    confidence = "High"
                    confidence_color = "green"
                elif rating_diff > 50:
                    confidence = "Medium"
                    confidence_color = "orange"
                else:
                    confidence = "Low"
                    confidence_color = "red"
                
                st.markdown(f"**Confidence Level:** :{confidence_color}[{confidence}]")
                
                if abs(result['rating_diff']) > 50:
                    favorite = result['home_team'] if result['rating_diff'] > 0 else result['away_team']
                    st.info(f"Favorite: {favorite} (Rating advantage: {abs(result['rating_diff']):.1f} points)")
                
                # Visualization
                st.subheader("Visualization")
                
                fig, axes = plt.subplots(2, 2, figsize=(12, 10))
                fig.suptitle(f"Match Analysis: {result['home_team']} vs {result['away_team']}", fontsize=14, fontweight='bold')
                
                # Rating comparison
                ax1 = axes[0, 0]
                teams = [result['home_team'], result['away_team']]
                ratings = [result['home_rating'], result['away_rating']]
                colors = ['#2E86AB', '#A23B72']
                bars = ax1.bar(teams, ratings, color=colors, alpha=0.7, edgecolor='black')
                ax1.set_ylabel('Team Rating')
                ax1.set_title('Team Rating Comparison')
                ax1.set_ylim(0, max(ratings) * 1.2)
                for bar, rating in zip(bars, ratings):
                    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                            f'{rating:.1f}', ha='center', va='bottom', fontweight='bold')
                
                # xG Comparison
                ax2 = axes[0, 1]
                xg_home = result['home_adv_stats'].get('offense_xG', 0)
                xg_away = result['away_adv_stats'].get('offense_xG', 0)
                xg_data = [xg_home, xg_away]
                bars = ax2.bar(teams, xg_data, color=colors, alpha=0.7, edgecolor='black')
                ax2.set_ylabel('Expected Goals (xG)')
                ax2.set_title('xG Comparison')
                ax2.set_ylim(0, max(xg_data) + 1 if max(xg_data) > 0 else 3)
                for bar, val in zip(bars, xg_data):
                    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                            f'{val:.2f}', ha='center', va='bottom', fontweight='bold')
                
                # Predicted score
                ax3 = axes[1, 0]
                scores = [result['home_goals'], result['away_goals']]
                bars = ax3.bar(teams, scores, color=colors, alpha=0.7, edgecolor='black')
                ax3.set_ylabel('Goals')
                ax3.set_title(f'Predicted Score: {result["home_goals"]} - {result["away_goals"]}')
                ax3.set_ylim(0, max(scores) + 2)
                for bar, score in zip(bars, scores):
                    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                            f'{score}', ha='center', va='bottom', fontsize=14, fontweight='bold')
                
                # Possession comparison
                ax4 = axes[1, 1]
                poss_home = result['home_adv_stats'].get('offense_possession', 0)
                poss_away = result['away_adv_stats'].get('offense_possession', 0)
                poss_data = [poss_home, poss_away]
                bars = ax4.bar(teams, poss_data, color=colors, alpha=0.7, edgecolor='black')
                ax4.set_ylabel('Possession (%)')
                ax4.set_title('Possession Comparison')
                ax4.set_ylim(0, 80)
                for bar, val in zip(bars, poss_data):
                    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                            f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')
                
                plt.tight_layout()
                st.pyplot(fig)

def run_app():
    main()

if __name__ == "__main__":
    run_app()# Trigger redeploy
