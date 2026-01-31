import streamlit as st
import whisper
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from redlines import Redlines
from audio_recorder_streamlit import audio_recorder
from gtts import gTTS
import language_tool_python
import io

st.set_page_config(page_title="Audio Grammar Coach", page_icon="🎤")

st.title("🎤 Audio Grammar Coach")
st.markdown("Record your voice. I'll fix your grammar and use a grammar engine to explain why.")

#models
@st.cache_resource
def load_whisper_model():
    print("Loading Whisper model...")
    return whisper.load_model("base")

@st.cache_resource
def load_grammar_model():
    print("Loading Grammar model...")
    tokenizer = AutoTokenizer.from_pretrained("vennify/t5-base-grammar-correction")
    model = AutoModelForSeq2SeqLM.from_pretrained("vennify/t5-base-grammar-correction")
    return tokenizer, model

@st.cache_resource
def load_explanation_engine():
    return language_tool_python.LanguageTool('en-US')

with st.spinner("Loading AI models..."):
    asr_model = load_whisper_model()
    grammar_tokenizer, grammar_model = load_grammar_model()
    explanation_tool = load_explanation_engine()

st.subheader("1. Record Audio")
audio_bytes = audio_recorder(
    text="Click to record",
    recording_color="#e8b62c",
    neutral_color="#6aa36f",
    icon_name="microphone",
    icon_size="2x",
)

if audio_bytes:
    with open("temp_audio.wav", "wb") as f:
        f.write(audio_bytes)
    
    
    st.subheader("2. Transcription")
    with st.spinner("Transcribing..."):
        #  english only conversion
        result = asr_model.transcribe("temp_audio.wav", language="en")
        original_text = result["text"]
        st.info(f"🗣️ You said: \"{original_text}\"")

    # grammar correction
    if original_text:
        st.subheader("3. Grammar Check")
        with st.spinner("Analyzing grammar..."):
            input_text = f"grammar: {original_text}"
            input_ids = grammar_tokenizer(input_text, return_tensors="pt").input_ids
            outputs = grammar_model.generate(input_ids, max_length=128)
            corrected_text = grammar_tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            diff = Redlines(original_text, corrected_text)
            st.markdown(diff.output_markdown, unsafe_allow_html=True)
            st.success(f"✅ Corrected: \"{corrected_text}\"")

            # why original text wrong
            matches = explanation_tool.check(original_text)
            
            if len(matches) > 0:
                with st.expander("💡 Why was this corrected?", expanded=True):
                    for match in matches:
                        if match.rule_id != 'MORFOLOGIK_RULE_EN_US':
                            st.write(f"**Error detected:** {match.message}")
                            st.caption(f"Category: {match.category}")
            elif original_text.strip().lower() != corrected_text.strip().lower():
                with st.expander("💡 Why was this corrected?", expanded=True):
                    st.write("The AI improved the sentence structure for better fluency.")
            else:
                st.balloons()
                st.write("🎉 Perfect grammar!")

            # tts
            st.subheader("4. Listen")
            with st.spinner("Generating audio..."):
                try:
                    tts = gTTS(text=corrected_text, lang='en')
                    mp3_fp = io.BytesIO()
                    tts.write_to_fp(mp3_fp)
                    st.audio(mp3_fp, format='audio/mp3')
                except Exception as e:
                    st.error("Audio generation failed. (Check internet connection).")