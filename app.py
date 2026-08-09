import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Page title
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰"
)

st.title("📰 Fake News Detection System")
st.write("Enter a news article to check whether it is Real or Fake.")

# Sample training data
news = [
    "The government announced a new education policy for students.",
    "Scientists developed a new technology to improve healthcare.",
    "The weather department issued a warning about heavy rainfall.",
    "The school announced holidays for students.",
    "The company reported an increase in its annual revenue.",
    "Scientists confirmed that the earth is flat and square.",
    "A famous actor announced that humans can live without food.",
    "Government gives free cars to every citizen.",
    "Drinking water can make people live forever.",
    "Aliens have officially taken control of the internet."
]

labels = [
    "Real",
    "Real",
    "Real",
    "Real",
    "Real",
    "Fake",
    "Fake",
    "Fake",
    "Fake",
    "Fake"
]

# Convert text into numerical features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(news)

# Train machine learning model
model = LogisticRegression()
model.fit(X, labels)

# User input
text = st.text_area(
    "Enter News Article:",
    placeholder="Type or paste the news here..."
)

# Prediction button
if st.button("🔍 Detect News"):

    if text.strip() == "":
        st.warning("Please enter a news article.")

    else:
        input_data = vectorizer.transform([text])
        prediction = model.predict(input_data)[0]

        if prediction == "Real":
            st.success("✅ This news is predicted as REAL.")
        else:
            st.error("❌ This news is predicted as FAKE.")

        st.info("Prediction completed using Machine Learning.")