import streamlit as st
import string
import re
import time
from typing import List, Tuple, Dict
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime
import numpy as np 
import io
from gtts import gTTS 

# -------------------------------
# App Config
# -------------------------------
SERVICE_TITLE = "🤖 Tech Consultancy FAQ Chatbot"
SERVICE_TAGLINE = "High-Confidence AI-powered Bot"
MODEL_NAME = 'all-MiniLM-L6-v2'
CONFIDENCE_THRESHOLD = 0.50 

# -------------------------------
# Initial FAQ Knowledge Base
# -------------------------------
INITIAL_FAQ_DATA: Dict[str, str] = {
    "What services do you provide?":
        "We offer comprehensive services in AI/ML, Modern Web Development, Cybersecurity, and IT Strategy & Consultancy.",
    "How can I contact support?":
        "You can contact our dedicated support team 24/7 via email at support@example.com or submit a ticket through our website's Contact Us form.",
    "What is NLP?":
        "NLP (Natural Language Processing) is a field of AI that enables computers to understand, interpret, and generate human language, bridging the gap between human communication and computer understanding.",
    "What is Python used for?":
        "Python is a versatile language used extensively in Artificial Intelligence, Machine Learning, Data Science, Web Development (backend with Django/Flask), Automation, and scripting tasks.",
    "Who developed this chatbot?":
        "This advanced chatbot was developed as a key professional portfolio project using Python and the Hugging Face ecosystem (Sentence-Transformers).",
    "What is the confidence score?":
        "The confidence score is the cosine similarity between your question's meaning and the closest FAQ question in our knowledge base. A higher score means a better match."
}
# STATIC SUGGESTIONS LIST (Used for the dropdown)
STATIC_SUGGESTIONS = list(INITIAL_FAQ_DATA.keys())

# -------------------------------
# Chatbot Core Class 
# -------------------------------
class FAQChatbot:
    """A class to encapsulate the FAQ chatbot's logic and state."""
    def __init__(self, faq_data: Dict[str, str], model_name: str, threshold: float):
        self.faq_data = faq_data
        self.model_name = model_name
        self.threshold = threshold
        self.stop_words = self._get_stop_words()
        self.model = self._load_model()
        self.faq_questions: List[str] = []
        if self.model:
            self.update_embeddings() 

    def _get_stop_words(self) -> set:
        common_stop_words = set([
            "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
            "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself",
            "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which",
            "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be",
            "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
            "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for",
            "with", "about", "against", "between", "into", "through", "during", "before", "after",
            "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
            "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all",
            "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
            "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just",
            "don", "should", "now", "would", "could", "shall"
        ])
        return common_stop_words

    def _load_model(self):
        try:
            with st.spinner(f"Loading AI Model ({self.model_name})... This may take a moment."):
                return SentenceTransformer(self.model_name) 
        except Exception as e:
            st.error(f"Error loading model: {e}. Please check your internet connection and ensure Sentence-Transformers is installed.")
            return None

    def normalize_text(self, text: str) -> str:
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        tokens = re.findall(r'\b\w+\b', text)
        return " ".join([t for t in tokens if t not in self.stop_words])

    def update_embeddings(self):
        global STATIC_SUGGESTIONS # Update global list if FAQ changes
        if self.model is None:
            return
        
        self.faq_questions = list(self.faq_data.keys())
        STATIC_SUGGESTIONS = list(self.faq_data.keys()) # Re-sync static list
        
        if not self.faq_questions:
            self.faq_embeddings = np.array([])
            return

        processed_faqs = [self.normalize_text(q) for q in self.faq_questions]
        try:
            self.faq_embeddings = self.model.encode(processed_faqs, convert_to_numpy=True)
        except Exception as e:
            st.error(f"Error computing embeddings: {e}")
            self.faq_embeddings = np.array([])


    def generate_response(self, user_input: str) -> Tuple[str, float, List[Tuple[str, float]], str]:
        """
        Generates the response.
        Returns: final_answer (display text), best_score (confidence), ranked_results (suggestions), pure_answer (TTS text)
        """
        if self.model is None or len(self.faq_embeddings) == 0:
            # FIX: Empty suggestions list is returned as matching is removed
            return "Bot is currently unavailable (Model or Data missing). Please check the Admin Panel.", 0.0, [], ""

        user_input = user_input.strip()
        user_clean = self.normalize_text(user_input)
        user_emb = self.model.encode([user_clean], convert_to_numpy=True)
        
        scores = cosine_similarity(user_emb, self.faq_embeddings)[0]

        ranked_idx = scores.argsort()[::-1][:3]
        
        # NOTE: We keep the ranked_results_raw purely to find the best_score for core logic
        ranked_results_raw = [(self.faq_questions[i], round(scores[i]*100, 2)) for i in ranked_idx]
        best_question, best_score = ranked_results_raw[0]
        
        # Suggestions list is always empty here, as matching is not needed for display
        empty_suggestions_list = [] 
        
        if best_score / 100.0 >= self.threshold:
            answer = self.faq_data[best_question]
            pure_answer = answer 
            final_answer = f"**Best Match Found:** 🎯\n\n{answer}"
        else:
            pure_answer = "I apologize. I need more information to answer that." 
            answer = "I apologize, but my current knowledge base doesn't have a direct, high-confidence answer for that specific question. Try rephrasing or check the related topics below."
            final_answer = f"**Low Confidence:** ⚠️\n\n{answer}"

        # FIX: Returning empty list for suggestions
        return final_answer, best_score, empty_suggestions_list, pure_answer


# -------------------------------
# Streamlit App Functions
# -------------------------------

@st.cache_resource
def get_chatbot_instance():
    """Initializes the chatbot instance once."""
    return FAQChatbot(INITIAL_FAQ_DATA, MODEL_NAME, CONFIDENCE_THRESHOLD)

BOT = get_chatbot_instance()

def generate_tts_audio(text_to_speak: str) -> io.BytesIO:
    """Generates audio bytes for the given text using gTTS with aggressive filtering and controlled speed."""
    
    clean_text = re.sub(r'[\*\#\n\r\t]', ' ', text_to_speak)
    clean_text = clean_text.encode('ascii', 'ignore').decode('ascii')
    clean_text = re.sub(r'\s+', ' ', clean_text).strip()
    
    if not clean_text:
        return None

    try:
        tts = gTTS(text=clean_text, lang='en', slow=False) 
        mp3_fp = io.BytesIO()
        tts.write_to_fp(mp3_fp)
        mp3_fp.seek(0)
        return mp3_fp
    except Exception as e:
        return None

def display_chat_history():
    """Renders the chat history with styling and alignment."""
    
    # Check if audio playback is requested on rerun, and play it
    if st.session_state.get('should_replay') and st.session_state.get('replay_audio_text'):
        st.session_state['should_replay'] = False
        audio_bytes = generate_tts_audio(st.session_state['replay_audio_text'])
        if audio_bytes:
            st.audio(audio_bytes, format='audio/mp3', autoplay=True, loop=False)

    # Display Welcome Message only if history is empty
    if not st.session_state.history:
        st.markdown(f"""
        <div style='background: #FFFDE7; padding:15px; border-radius:10px; margin:10px 0; border: 1px solid #FFEB3B; color: #333333;'>
        <b>👋 Welcome to the {SERVICE_TITLE}!</b>
        <br>I specialize in answering questions about **AI/ML, Web Development, Cybersecurity, and IT Consultancy services.**
        <br>Feel free to ask questions like: <i>"What services do you provide?"</i> or <i>"What is Python used for?"</i>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("## 💬 Chat History")
    
    # Iterate through history in normal order (newest at bottom)
    for item in st.session_state.history: 
        if item[0] == "You":
            user_text, timestamp = item[1], item[2]
            # User Message (Aligned Right)
            st.markdown(f"""
            <div style='
                background: linear-gradient(135deg, #BBDEFB, #90CAF9); 
                padding:12px; 
                border-radius:18px 18px 2px 18px; 
                margin:10px 0; 
                max-width:80%; 
                margin-left: auto; 
                color: #000000; 
                box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
            '>
            <b>🧑 You:</b> {user_text}
            <div style='text-align: right; font-size: 0.7em; color: #424242;'>{timestamp.strftime('%H:%M:%S')}</div>
            </div>
            """, unsafe_allow_html=True)
        
        elif item[0] == "Bot": # Standard Bot Response
            try:
                # Note: suggestions list is now always empty from generate_response, but we need to unpack 6 items
                _, answer, confidence, suggestions, timestamp, pure_answer = item 
            except ValueError:
                st.warning("Skipping corrupted chat history entry. Please clear chat.")
                continue 
            
            # Bot Message (Aligned Left)
            st.markdown(f"""
            <div style='
                background: linear-gradient(135deg, #E1BEE7, #CE93D8); 
                padding:12px; 
                border-radius:18px 18px 18px 2px; 
                margin:10px 0; 
                max-width:80%; 
                color: #000000; 
                box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
            '>
            <b>🤖 Bot:</b> {answer}
            <div style='font-size: 0.7em; color: #424242;'>Confidence: {confidence:.2f}% | {timestamp.strftime('%H:%M:%S')}</div>
            </div>
            """, unsafe_allow_html=True)

        elif item[0] == "System": # Empty Input Message Handling
            sys_msg, timestamp = item[1], item[2]
            st.markdown(f"""
            <div style='background: #FFCDD2; padding:8px; border-radius:10px; margin:5px 0; max-width:60%; color: #B71C1C; font-size: 0.9em;'>
            ⚠️ **System Alert:** {sys_msg}
            <div style='text-align: right; font-size: 0.7em; color: #B71C1C;'>{timestamp.strftime('%H:%M:%S')}</div>
            </div>
            """, unsafe_allow_html=True)

def admin_panel():
    """Renders the administrative panel in the sidebar."""
    with st.sidebar:
        st.header("⚙️ Admin Panel")
        
        st.session_state.admin_mode = st.checkbox("🔑 Enable Admin Mode", value=st.session_state.admin_mode)

        if st.session_state.admin_mode:
            st.subheader("➕ Add / Update FAQ")
            with st.form(key="admin_faq_form", clear_on_submit=True):
                new_q = st.text_input("Question to Add/Update", key="admin_q")
                new_a = st.text_area("Corresponding Answer", key="admin_a")
                
                admin_submit = st.form_submit_button("Submit FAQ Update")
                
                if admin_submit:
                    if new_q.strip() and new_a.strip():
                        BOT.faq_data[new_q.strip()] = new_a.strip()
                        # Update static list
                        global STATIC_SUGGESTIONS
                        STATIC_SUGGESTIONS = list(BOT.faq_data.keys())
                        BOT.update_embeddings()
                        st.success(f"✅ FAQ '{new_q.strip()}' added/updated successfully! Embeddings recomputed.")
                    else:
                        st.error("❌ Both Question and Answer must be provided.")
            
            st.subheader("📊 Current Knowledge Base")
            st.write(f"Total FAQs: **{len(BOT.faq_data)}**")
            st.write(f"Confidence Threshold: **{BOT.threshold*100:.0f}%**")

def display_related_questions():
    """
    Displays static suggested questions for idea generation.
    """
    
    # Use the global static list
    suggestions = STATIC_SUGGESTIONS
    
    if suggestions:
        st.markdown("---")
        # FIX: The dropdown is now purely for suggestions, always expanded
        with st.expander("💡 Suggested Questions (Available Topics)", expanded=True): 
            st.caption("You can ask about any of these topics to get a high-confidence answer:")
            
            # Display the static list of questions
            for q in suggestions:
                st.write(f"- {q}")
        
# -------------------------------
# Main App Execution 
# -------------------------------
def main():
    """Main function to run the Streamlit app."""
    st.set_page_config(page_title=SERVICE_TITLE, page_icon="🤖", layout="centered")
    st.markdown(f"# {SERVICE_TITLE}\n### {SERVICE_TAGLINE}\n---")

    # Initialize Session State
    if "history" not in st.session_state:
        st.session_state.history = []
    elif any(len(item) < 6 and item[0] == "Bot" for item in st.session_state.history):
        st.session_state.history = []
        st.warning("Chat history format updated. Clearing old history to prevent errors.")

    if "admin_mode" not in st.session_state:
        st.session_state.admin_mode = False
    if 'should_replay' not in st.session_state:
        st.session_state['should_replay'] = False
    if 'replay_audio_text' not in st.session_state:
        st.session_state['replay_audio_text'] = ""
    
    # Remove unused persistence states
    # if 'last_confidence' not in st.session_state: ... removed
    # if 'last_suggestions' not in st.session_state: ... removed

    admin_panel()
    
    # Display the chat history first
    display_chat_history()
    
    # Related Questions placement (before input)
    display_related_questions() 
    
    # Input Area Container
    input_container = st.container()
    
    with input_container:
        # Clear Chat Button 
        col_clear, col_spacer = st.columns([1, 4])
        with col_clear:
            clear_button = st.button("🗑️ Clear Chat", key="clear_chat_button")

        # The Chat Input Form
        with st.form(key='chat_form', clear_on_submit=True):
            user_query = st.text_input("💬 Ask me anything about our services...", key="user_input_box", label_visibility="collapsed") 
            send_button = st.form_submit_button("⬆️ Send")

    # --- Logic Checks ---
    
    # 1. Clear Logic
    if clear_button:
        st.session_state.history = []
        st.rerun()

    # 2. Submission Logic
    if send_button: # Check submission first
        user_query_stripped = user_query.strip()
        
        if not user_query_stripped:
            # Handle empty input
            st.session_state.history.append(("System", "Please type a question or phrase before sending.", datetime.now()))
            st.rerun() 

        # Actual Processing Logic
        with st.spinner("🧠 Analyzing and generating response..."):
            time.sleep(1.0) 
            # Note: suggestions list is ignored here, only needed for history tuple
            final_answer, confidence, suggestions_ignored, pure_answer = BOT.generate_response(user_query)

        # Append to history
        st.session_state.history.append(("You", user_query_stripped, datetime.now()))
        st.session_state.history.append(("Bot", final_answer, confidence, [], datetime.now(), pure_answer))
        
        # Set the flag for immediate audio playback
        st.session_state['replay_audio_text'] = pure_answer
        st.session_state['should_replay'] = True
        
        st.rerun()


if __name__ == "__main__":
    main()