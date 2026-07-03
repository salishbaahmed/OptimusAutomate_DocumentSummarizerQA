import streamlit as st

st.set_page_config(page_title="Test")

# Example of text that might cause backticks
test_text = "This is $18.4 million and another $12 million. Total is $30.4 million."

escaped_text = test_text.replace("$", "\\$")

st.markdown("1. st.write with escaped text:")
st.write(f"_{escaped_text}_")

st.markdown("2. st.markdown with escaped text, unsafe_allow_html=False:")
st.markdown(escaped_text, unsafe_allow_html=False)

st.markdown("3. st.markdown with escaped text, unsafe_allow_html=True:")
st.markdown(escaped_text, unsafe_allow_html=True)

st.markdown("4. html block with escaped text, unsafe_allow_html=True:")
st.markdown(f"<div>{escaped_text}</div>", unsafe_allow_html=True)

st.markdown("5. html block without escape, unsafe_allow_html=True:")
st.markdown(f"<div>{test_text}</div>", unsafe_allow_html=True)

st.markdown("6. st.markdown replace with HTML entity:")
st.markdown(test_text.replace("$", "&#36;"), unsafe_allow_html=True)
