import streamlit as st
from rag import process_urls, generate_answer

# ----------------------------
# UI Styling
# ----------------------------
st.markdown("""
<style>
div.stButton > button:first-child {
    background-color: #262730;
    color: white;
    border-radius: 6px;
    padding: 0.4em 1.2em;
    font-size: 15px;
    margin-top: 5px;
}
div.stButton {
    text-align: left;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------
# Title and Initialization
# ----------------------------
st.title("🧠 Real Estate Research Assistant")

# Track whether URLs have been processed
if "urls_processed" not in st.session_state:
    st.session_state.urls_processed = False

# ----------------------------
# Sidebar for URLs
# ----------------------------
st.sidebar.header("🔗 Add URLs to Process")

url1 = st.sidebar.text_input("URL 1")
url2 = st.sidebar.text_input("URL 2")
url3 = st.sidebar.text_input("URL 3")

status_placeholder = st.empty()

process_url_button = st.sidebar.button("📄 Process URLs")

# ----------------------------
# Process URLs Section
# ----------------------------
if process_url_button:
    urls = [url for url in (url1, url2, url3) if url.strip()]
    if not urls:
        status_placeholder.warning("⚠️ You must provide at least one valid URL.")
    else:
        status_placeholder.info("🧹 Clearing previous database and preparing new vector store...")
        with st.spinner("⚙️ Rebuilding components and processing new URLs..."):
            for status in process_urls(urls):
                status_placeholder.info(status)
        status_placeholder.success("✅ URLs processed successfully! Vector store refreshed.")
        st.session_state.urls_processed = True  # ✅ Mark as processed

# ----------------------------
# Question Input Section
# ----------------------------
st.subheader("💬 Ask a Question about the Processed Content")

query = st.text_input("Type your question here:")
ask_button = st.button("Enter ➤")

# ----------------------------
# Generate or Warn
# ----------------------------
if ask_button:
    if not query.strip():
        st.warning("⚠️ Please enter a question before clicking Enter.")
    elif not st.session_state.urls_processed:
        st.warning("⚠️ Please process the URLs first before asking a question.")
    else:
        with st.spinner("🧠 Generating answer..."):
            answer, sources = generate_answer(query)

        if answer.startswith("⚠️"):
            st.warning(answer)
        else:
            st.header("Answer:")
            st.write(answer)
            if sources:
                st.subheader("Sources:")
                for source in sources:
                    st.write(f"- {source}")
