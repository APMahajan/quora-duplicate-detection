
import streamlit as st
import joblib
from scipy.sparse import hstack
from rapidfuzz.fuzz import token_sort_ratio, token_set_ratio

# Load trained model and vectorizer
model = joblib.load("quora_model.pkl")
tfidf = joblib.load("tfidf.pkl")

st.set_page_config(
    page_title="Quora Duplicate Question Detector",
    page_icon="🔍"
)

st.title("🔍 Quora Duplicate Question Detector")
st.write("Check whether two questions have similar meanings.")

q1 = st.text_area("Enter Question 1")
q2 = st.text_area("Enter Question 2")

def common_words(q1, q2):
    words1 = set(q1.lower().split())
    words2 = set(q2.lower().split())

    common = len(words1.intersection(words2))
    total = len(words1) + len(words2)

    return common, total, common / (total + 1e-6)

def predict_duplicate(q1, q2):
    q1_vec = tfidf.transform([q1])
    q2_vec = tfidf.transform([q2])

    text_feature = abs(q1_vec - q2_vec)

    common, total, share = common_words(q1, q2)

    features = [[
        len(q1),
        len(q2),
        len(q1.split()),
        len(q2.split()),
        common,
        total,
        share,
        token_sort_ratio(q1, q2),
        token_set_ratio(q1, q2)
    ]]

    final_features = hstack([text_feature, features]).tocsr()

    prediction = model.predict(final_features)[0]
    probability = model.predict_proba(final_features)[0][1]

    return prediction, probability

if st.button("Check Duplicate"):
    if not q1.strip() or not q2.strip():
        st.warning("Please enter both questions.")
    else:
        prediction, probability = predict_duplicate(q1, q2)

        if prediction == 1:
            st.success("These questions are likely duplicates!")
        else:
            st.info("These questions are likely not duplicates.")

        st.metric(
            "Duplicate Probability",
            f"{probability * 100:.2f}%"
        )
