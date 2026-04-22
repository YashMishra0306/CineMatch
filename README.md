# 🎬 CineApp – Movie Recommendation System

CineApp is a hybrid movie recommendation system that combines:
- Machine Learning (RF, XGBoost, Stacking)
- LLM-based features
- FAISS for fast retrieval
- MMR for diversity optimization

## 🚀 Features
- Personalized recommendations
- Accuracy + Diversity trade-off
- Fuzzy search for movie names (RapidFuzz)
- Interactive UI (Flask + HTML)

## 📊 Dataset
- MovieLens 32M dataset

## 🧠 Model
Feature vector includes:
- Similarity
- Popularity
- User preference
- Genre match
- LLM score

## ⚙️ How to Run

```bash
pip install -r requirements.txt
python app.py