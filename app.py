import streamlit as st
import numpy as np
import tensorflow as tf
import pickle
import os
from groq import Groq
from dotenv import load_dotenv

# Load Environment Variables
load_dotenv()

# Explicitly pull the key from os.environ to ensure it's loaded
api_key_from_env = os.environ.get("GROQ_API_KEY")

# Initialize Groq Client safely
if api_key_from_env:
    client = Groq(api_key=api_key_from_env)
else:
    # Fallback: if .env fails, we can check Streamlit secrets or prompt a text input
    st.error("⚠️ GROQ_API_KEY not found in your environment! Please check your .env file.")
    st.stop()

# Load TensorFlow Model and Label Decoder
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model('career_model.h5')
    with open('job_mapping.pkl', 'rb') as f:
        job_mapping = pickle.load(f)
    return model, job_mapping

try:
    model, job_mapping = load_assets()
except Exception as e:
    st.error("Model assets not found. Please run 'python train_model.py' first.")
    st.stop()

# Initialize Session State for Progress Tracking
if "progress_log" not in st.session_state:
    st.session_state.progress_log = []

# --- UI Header ---
st.set_page_config(page_title="AI Career Navigator", page_icon="🚀", layout="wide")
st.title("🚀 Intern AI Career Navigator (Groq Powered)")
st.subheader("Discover your ideal career path, track your progress, and get fast AI-generated learning roadmaps.")

# --- Sidebar / Progress Tracking ---
st.sidebar.header("🎯 Your Progress Tracker")
if not st.session_state.progress_log:
    st.sidebar.info("No goals added yet. Generate a recommendation to start tracking milestones!")
else:
    st.sidebar.write("Check off completed milestones below:")
    for idx, milestone in enumerate(st.session_state.progress_log):
        completed = st.sidebar.checkbox(milestone["task"], key=f"task_{idx}", value=milestone["done"])
        st.session_state.progress_log[idx]["done"] = completed

# --- Main Form Content ---
col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("### 📝 Profile Input")
    
    # 1. Skills Multi-select
    available_skills = ["Python", "Prompt Engineering", "AI Management", "Agile Management", "Web Development", "Cloud Computing"]
    selected_skills = st.multiselect("Select your top technical & management skills:", available_skills)
    
    # 2. Text input for context / interests
    user_interests = st.text_area("Describe your professional interests or career goals:", 
                                  placeholder="e.g., I want to build production-ready GenAI apps and lead technical teams.")
    
    submit_btn = st.button("Generate Career Path ⚡", type="primary")

with col2:
    st.markdown("### 🗺️ Your Personalized Recommendations")
    
    if submit_btn:
        if not selected_skills:
            st.warning("Please select at least one skill to let the AI analyze your profile.")
        else:
            with st.spinner("Analyzing profile with TensorFlow & Groq..."):
                # Encode user skills to a binary array for TensorFlow input
                input_vector = [1 if skill in selected_skills else 0 for skill in available_skills]
                input_array = np.array([input_vector])
                
                # Predict Career Role using TensorFlow
                predictions = model.predict(input_array)
                predicted_class = np.argmax(predictions)
                suggested_role = job_mapping[predicted_class]
                
                st.success(f"🏆 Best Matched Role: **{suggested_role}**")
                
                # Format a crisp prompt for Groq to generate the Learning Path
                prompt = f"""
                You are an expert technical career coach. 
                An intern with the following profile wants a learning roadmap:
                - Target Role (Predicted by our ML model): {suggested_role}
                - Current Skills: {', '.join(selected_skills)}
                - Personal Interests/Goals: {user_interests}
                
                Provide a structured, step-by-step learning roadmap to bridge any gaps and master this role. 
                Keep it highly actionable and include exactly 3 clear milestone goals that they can add to their progress tracker.
                Format the final 3 milestone tracking goals clearly at the bottom under the text 'TRACKING_GOALS:' followed by a comma-separated list.
                """
                
                # Request response from Groq using llama-3.3-70b-versatile
                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {"role": "system", "content": "You are a helpful and professional tech career counselor."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.7
                )
                
                raw_output = response.choices[0].message.content
                
                # Separate the visible roadmap from the tracking goals parser
                if "TRACKING_GOALS:" in raw_output:
                    roadmap_text, goals_part = raw_output.split("TRACKING_GOALS:")
                    st.markdown(roadmap_text)
                    
                    # Process goals to add to sidebar state automatically
                    new_goals = [g.strip() for g in goals_part.split(",") if g.strip()]
                    st.session_state.progress_log = [{"task": goal, "done": False} for goal in new_goals]
                    st.rerun()
                else:
                    st.markdown(raw_output)