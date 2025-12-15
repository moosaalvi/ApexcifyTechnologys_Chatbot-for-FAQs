# 🚀 Semantic FAQ Chatbot: Voice-Enabled System

## ✨ Overview

This project is a highly refined, professional FAQ (Frequently Asked Questions) Chatbot built using Python and Streamlit. It demonstrates robust Natural Language Processing (NLP) capabilities via **Sentence-Transformers** for semantic matching, ensuring high-confidence answers based on user intent.

The final version is optimized for exceptional User Experience (UX) and professional demonstration environments.

This project was developed as **Task 2** during my internship.

## 🌟 Key Features & UX Enhancements

1.  **Semantic Core:** Uses `all-MiniLM-L6-v2` for high-accuracy intent matching and confidence scoring.
2.  **Professional Voice Output (TTS):** Integrated with `gTTS` to speak the chatbot's main answer automatically. The voice output is strictly filtered to exclude technical details, emojis, or system alerts, ensuring a professional auditory experience (Speech speed is optimized).
3.  **Static Suggested Questions:** The "Suggested Questions" dropdown is always visible, offering a consistent and helpful list of topics the user can ask about, improving user guidance (Idea Generation).
4.  **Admin Panel:** Allows real-time addition/updation of the FAQ knowledge base without application restart.
5.  **Clean & Robust UI:**
    * **Chat Alignment:** User messages are aligned right, Bot messages left.
    * **State Management:** Robust Streamlit Session State logic handles audio playback, persistence, and prevents crashes from corrupted history.
    * **Input Handling:** Explicit system messages for empty input.

## 🛠️ Tech Stack

* **Language:** Python 3.x
* **Web Framework:** Streamlit
* **NLP/AI:** Sentence-Transformers (`all-MiniLM-L6-v2`)
* **Voice Output:** gTTS (Google Text-to-Speech)
* **Similarity:** Scikit-learn (`cosine_similarity`)
* **Environment:** `numpy`, `io`, `re`

## ⚙️ Installation and Setup

1.  **Dependencies:** Ensure you have the required libraries installed:
    ```bash
    pip install streamlit sentence-transformers scikit-learn numpy gTTS
    ```

2.  **Run the Streamlit App:**
    ```bash
    streamlit run chatbot.py 
    ```

## 🚀 How to Demo

1.  Ask a question close to the FAQ (e.g., "What services are offered?") to see a **High-Confidence** match and hear the TTS response.
2.  Ask an irrelevant question (e.g., "What is the capital of France?") to see the **Low-Confidence** message, confirming the semantic boundaries of the bot's knowledge base.
3.  Observe the **Suggested Questions** list remaining consistent throughout the interaction.

---