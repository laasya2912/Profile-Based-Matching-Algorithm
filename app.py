import streamlit as st
import pandas as pd
import re
from datetime import datetime

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# -----------------------------
# Load Dataset
# -----------------------------
users = pd.read_csv("users.csv")
feedback = pd.read_csv("feedback.csv")
# -----------------------------
# Text Preprocessing
# -----------------------------
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = []

    for word in text.split():
        if word not in stop_words:
            words.append(lemmatizer.lemmatize(word))

    return " ".join(words)

users["combined_text"] = users["professional_summary"] + " " + users["about_me"]
users["clean_text"] = users["combined_text"].apply(clean_text)

# -----------------------------
# TF-IDF
# -----------------------------
vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(users["clean_text"])

similarity_matrix = cosine_similarity(tfidf_matrix)

# -----------------------------
# MBTI
# -----------------------------
mbti_pairs = {

    ("INTJ","ENFP"):100,
    ("ENFP","INTJ"):100,

    ("ENTJ","INFP"):95,
    ("INFP","ENTJ"):95,

    ("INFJ","ENTP"):95,
    ("ENTP","INFJ"):95,

    ("ENFJ","INFP"):95,
    ("INFP","ENFJ"):95,

    ("INTP","ENTJ"):90,
    ("ENTJ","INTP"):90,

    ("ISTJ","ESFP"):85,
    ("ESFP","ISTJ"):85,

    ("ISFJ","ESTP"):85,
    ("ESTP","ISFJ"):85,

    ("ISTP","ESFJ"):80,
    ("ESFJ","ISTP"):80,

    ("ISFP","ESTJ"):80,
    ("ESTJ","ISFP"):80
}

def get_mbti_score(a,b):

    if a==b:
        return 80

    return mbti_pairs.get((a,b),60)

# -----------------------------
# Location
# -----------------------------
def get_location_score(city1, city2):

    if city1 == city2:
        return 100

    nearby = {
        "Hyderabad": ["Warangal", "Vijayawada"],
        "Bangalore": ["Mysore"],
        "Chennai": ["Vellore"],
        "Mumbai": ["Pune"],
        "Delhi": ["Noida", "Gurgaon"]
    }

    if city1 in nearby and city2 in nearby[city1]:
        return 80

    return 50
def get_user_weights(user_id):

    user_feedback = feedback[feedback["user_id"] == user_id]

    # Default weights
    text_weight = 0.5
    mbti_weight = 0.3
    location_weight = 0.2

    # If no feedback yet, use default weights
    if len(user_feedback) == 0:
        return text_weight, mbti_weight, location_weight

    acceptance_rate = user_feedback["action"].mean()

    # Adjust weights based on acceptance rate
    if acceptance_rate >= 0.7:
        text_weight = 0.6
        mbti_weight = 0.2
        location_weight = 0.2

    elif acceptance_rate <= 0.3:
        text_weight = 0.4
        mbti_weight = 0.4
        location_weight = 0.2

    return text_weight, mbti_weight, location_weight
# -----------------------------
# Compatibility
# -----------------------------
def compatibility(i, j, user_id):

    text_score = similarity_matrix[i][j] * 100

    mbti_score = get_mbti_score(
        users.loc[i, "mbti"],
        users.loc[j, "mbti"]
    )

    location_score = get_location_score(
        users.loc[i, "city"],
        users.loc[j, "city"]
    )

    text_weight, mbti_weight, location_weight = get_user_weights(user_id)

    final_score = (
        text_weight * text_score +
        mbti_weight * mbti_score +
        location_weight * location_score
    )

    return {
        "text": round(text_score, 2),
        "mbti": mbti_score,
        "location": location_score,
        "final": round(final_score, 2)
    }

## -----------------------------
# Recommendation Function
# -----------------------------
def recommend_matches(user_id):

    if user_id not in users["user_id"].values:
        return []

    idx = users[users["user_id"] == user_id].index[0]

    results = []

    for i in range(len(users)):

        if i != idx:

            score_details = compatibility(idx, i, user_id)

            results.append((i, score_details))

    results.sort(
        key=lambda x: x[1]["final"],
        reverse=True
    )

    return results[:5]

# -----------------------------
# Streamlit UI
# -----------------------------
selected_user = st.selectbox(
    "Select User",
    users["user_id"]
)

if st.button("Find Matches"):

    matches = recommend_matches(selected_user)

    st.success("Top 5 Recommended Matches")

    for idx, score in matches:

        st.markdown("---")

        st.subheader(users.loc[idx, "name"])

        st.write("**User ID:**", users.loc[idx, "user_id"])
        st.write("**Profession:**", users.loc[idx, "profession"])
        st.write("**Industry:**", users.loc[idx, "industry"])
        st.write("**City:**", users.loc[idx, "city"])
        st.write("**MBTI:**", users.loc[idx, "mbti"])
        st.write("**Interests:**", users.loc[idx, "interests"])

        st.write("**Text Similarity:**", score["text"])
        st.write("**MBTI Score:**", score["mbti"])
        st.write("**Location Score:**", score["location"])

        st.success(f"Compatibility Score: {score['final']} %")

        text_w, mbti_w, loc_w = get_user_weights(selected_user)
        st.caption(
            f"Current Weights → Text: {text_w:.1f}, MBTI: {mbti_w:.1f}, Location: {loc_w:.1f}"
        )

        col1, col2 = st.columns(2)

        with col1:
            if st.button("👍 Accept", key=f"accept_{users.loc[idx, 'user_id']}"):

                new_feedback = pd.DataFrame({
                    "user_id": [selected_user],
                    "matched_user_id": [users.loc[idx, "user_id"]],
                    "action": [1],
                    "timestamp": [datetime.now().strftime("%Y-%m-%d")]
                })

                feedback_updated = pd.concat([feedback, new_feedback], ignore_index=True)
                feedback_updated.to_csv("feedback.csv", index=False)

                st.success("✅ Feedback saved successfully!")

        with col2:
            if st.button("👎 Reject", key=f"reject_{users.loc[idx, 'user_id']}"):

                new_feedback = pd.DataFrame({
                    "user_id": [selected_user],
                    "matched_user_id": [users.loc[idx, "user_id"]],
                    "action": [0],
                    "timestamp": [datetime.now().strftime("%Y-%m-%d")]
                })

                feedback_updated = pd.concat([feedback, new_feedback], ignore_index=True)
                feedback_updated.to_csv("feedback.csv", index=False)

                st.warning("❌ Feedback saved successfully!")