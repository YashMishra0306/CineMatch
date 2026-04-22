from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import pickle
import faiss
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

app = Flask(__name__)
CORS(app)

# ──────────────────────────────────────────────
# LOAD EVERYTHING FROM FILES
# ──────────────────────────────────────────────
print("Loading models and data...")

with open('models.pkl', 'rb') as f:
    saved = pickle.load(f)

rf             = saved['rf']
xgb            = saved['xgb']
scaler         = saved['scaler']
meta           = saved['meta']
movie_pop      = saved['movie_pop']
max_pop        = saved['max_pop']
user_avg       = saved['user_avg']
global_avg     = saved['global_avg']
movie_genre    = saved['movie_genre']
genre_pop      = saved['genre_pop']
movieId_to_idx = saved['movieId_to_idx']

embeddings  = np.load('embeddings.npy').astype('float32')
movie_texts = pd.read_csv('movie_texts.csv')
movies      = pd.read_csv('movies.csv')

# Rebuild FAISS index from saved embeddings
faiss_index = faiss.IndexFlatL2(embeddings.shape[1])
faiss_index.add(embeddings)

# Load sentence transformer for encoding user queries
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

print("✅ Everything loaded. Starting server...")

# ──────────────────────────────────────────────
# MOOD → GENRE MAPPING
# ──────────────────────────────────────────────
MOOD_GENRES = {
    "happy":      ["Comedy", "Animation", "Musical"],
    "sad":        ["Drama", "Romance"],
    "excited":    ["Action", "Adventure", "Sci-Fi"],
    "scared":     ["Horror", "Thriller", "Mystery"],
    "thoughtful": ["Documentary", "Drama", "History"],
    "romantic":   ["Romance", "Drama"],
    "bored":      ["Action", "Comedy", "Adventure"],
    "nostalgic":  ["Animation", "Family", "Musical"],
}

# ──────────────────────────────────────────────
# INTERNAL HELPERS
# ──────────────────────────────────────────────

def _genre_score(genres_str):
    genres = genres_str.split('|')
    scores = [genre_pop.get(g, 0) for g in genres]

    return np.mean(scores) / (max(genre_pop.values()) + 1e-9)

def _build_query_vec(genres, watched, mood):
    if mood:
        mood_tags = MOOD_GENRES.get(mood.lower(), [])
    else:
        mood_tags = []
    all_genres = list(set(genres + mood_tags))
    text = f"{' '.join(watched[:5])} Genres: {'|'.join(all_genres)} Tags: {mood}"
    return embed_model.encode([text])[0].astype('float32')

def _mmr(query_vec, cand_vecs, lam=0.7, top_k=20):
    n     = len(cand_vecs)
    top_k = min(top_k, n)
    sim_q   = cosine_similarity([query_vec], cand_vecs)[0]
    sim_mat = cosine_similarity(cand_vecs)
    selected, remaining = [], list(range(n))
    for _ in range(top_k):
        if not selected:
            chosen = remaining[int(np.argmax(sim_q[remaining]))]
        else:
            scores = [
                lam * sim_q[c] - (1 - lam) * max(sim_mat[c][s] for s in selected)
                for c in remaining
            ]

            chosen = remaining[int(np.argmax(scores))]
        selected.append(chosen)
        remaining.remove(chosen)
    return selected

def _build_feats(movie_ids, query_vec, cand_vecs):
    max_p = max(movie_pop.values()) + 1e-9
    feats = []
    for mid, vec in zip(movie_ids, cand_vecs):
        feats.append([
            float(cosine_similarity([query_vec], [vec])[0][0]),
            np.log1p(movie_pop.get(mid, 0)),
            (global_avg - 1) / 4.0,
            _genre_score(movie_genre.   get(mid, '')),
            float(np.clip(movie_pop.get(mid, 0) / max_p, 0.1, 0.9))
        ])
    return np.array(feats)

def _predict(X):
    Xs     = scaler.transform(X)
    rf_pr  = rf.predict_proba(Xs)[:, 1]
    xgb_pr = xgb.predict_proba(Xs)[:, 1]
    return meta.predict_proba(np.column_stack([rf_pr, xgb_pr, Xs[:, 4]]))[:, 1]

# ──────────────────────────────────────────────
# ROUTES
# ──────────────────────────────────────────────

@app.route('/recommend', methods=['POST'])
def recommend():
    body    = request.json
    genres  = body.get('genres',  [])
    watched = body.get('watched', [])
    mood    = body.get('mood',    '')
    top_n   = int(body.get('top_n', 5))

    query_vec = _build_query_vec(genres, watched, mood)
    _, I      = faiss_index.search(query_vec.reshape(1, -1), 50)
    cand_idx  = I[0]
    cand_vecs = embeddings[cand_idx]
    sel       = _mmr(query_vec, cand_vecs, lam=0.7, top_k=25)
    sel_g     = cand_idx[sel]
    sel_vecs  = embeddings[sel_g]
    sel_mids  = movie_texts.iloc[sel_g]['movieId'].tolist()
    ###################################
    # 🔥 GENRE FILTER (ADD HERE)
    # 🔥 GENRE FILTER
    if genres:
        filtered_mids = []
        filtered_vecs = []

        for mid, vec in zip(sel_mids, sel_vecs):
            row = movies[movies['movieId'] == mid]
            if row.empty:
                continue

            movie_genres = row.iloc[0]['genres'].split('|')

            if any(g in movie_genres for g in genres):
                filtered_mids.append(mid)
                filtered_vecs.append(vec)

        if len(filtered_mids) > 0:
            sel_mids = filtered_mids
            sel_vecs = np.array(filtered_vecs)

    # ✅ ALWAYS RUN (OUTSIDE IF)
    scores = _predict(_build_feats(sel_mids, query_vec, sel_vecs))
    order  = np.argsort(scores)[::-1][:top_n]

    results = []
    for rank, i in enumerate(order):
        mid = sel_mids[i]
        row = movies[movies['movieId'] == mid]
        if row.empty:
            continue
        row = row.iloc[0]
        results.append({
            "rank":   rank + 1,
            "title":  row['title'],
            "genres": row['genres'].replace('|', ', '),
            "score":  round(float(scores[i]), 3),
        })

    return jsonify({"recommendations": results})


@app.route('/check', methods=['POST'])
def check_movie():
    body        = request.json
    title_query = body.get('movie_title', '').strip().lower()
    genres      = body.get('genres',  [])
    watched     = body.get('watched', [])
    mood        = body.get('mood',    '')

    # matches = movies[movies['title'].str.lower().str.contains(title_query, na=False)] ################3


    from rapidfuzz import process, fuzz

    titles = movies['title'].tolist()

    match = process.extractOne(
        title_query,
        titles,
        scorer=fuzz.token_sort_ratio
    )

    if match is None:
        return jsonify({
            "found": False,
            "message": f"No match found for '{title_query}'"
        })

    matched_title, score, idx = match

    if score < 50:
        return jsonify({
            "found": False,
            "message": f"No close match found for '{title_query}'"
        })

    target = movies.iloc[idx]
    #     return jsonify({"found": False,
    #                     "message": f"No movie found matching '{title_query}'"})

    # target     = matches.iloc[0] ###########################33
    target_mid = target['movieId']
    if target_mid not in movieId_to_idx:
        return jsonify({"found": False, "message": "Movie not in embedding index."})

    target_vec = embeddings[movieId_to_idx[target_mid]]
    query_vec  = _build_query_vec(genres, watched, mood)
    score      = float(_predict(
        _build_feats([target_mid], query_vec, np.array([target_vec]))
    )[0])

    if score >= 0.65:
        verdict, msg = "strong_yes", "Great match for your taste! 🎯"
    elif score >= 0.45:
        verdict, msg = "maybe",      "Partial match — could work. 🤔"
    else:
        verdict, msg = "no",         "Probably not the best fit right now. ❌"

    return jsonify({
        "found":   True,
        "title":   target['title'],
        "genres":  target['genres'].replace('|', ', '),
        "score":   round(score, 3),
        "verdict": verdict,
        "message": msg,
    })


@app.route('/genres', methods=['GET'])
def get_genres():
    all_genres = sorted(set(
        g for gs in movies['genres']
        for g in gs.split('|')
        if g != '(no genres listed)'
    ))
    return jsonify({"genres": all_genres})


if __name__ == '__main__':
    app.run(port=5000, debug=False)