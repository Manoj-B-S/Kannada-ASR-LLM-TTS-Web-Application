from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import whisper
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import speech_recognition as sr
from gtts import gTTS
import os
import tempfile
import uuid
from pydub import AudioSegment
import io
import base64
import numpy as np
import soundfile as sf
import librosa
from googletrans import Translator

app = Flask(__name__)
CORS(app)

class KannadaASRLLMTTS:
    def __init__(self):
        print("Initializing Kannada ASR-LLM-TTS system...")
        
        # Initialize Whisper for ASR (supports Kannada)
        print("Loading Whisper model...")
        self.whisper_model = whisper.load_model("base")
        
        # Initialize a multilingual LLM (using a smaller model for local processing)
        print("Loading LLM model...")
        try:
            # Using a lightweight multilingual model
            self.tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
            self.llm_model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small")
            self.llm_pipeline = pipeline("text-generation", 
                                       model=self.llm_model, 
                                       tokenizer=self.tokenizer,
                                       max_length=100,
                                       do_sample=True,
                                       temperature=0.7)
        except Exception as e:
            print(f"Error loading LLM: {e}")
            self.llm_pipeline = None
        
        # Initialize speech recognition for fallback
        self.recognizer = sr.Recognizer()
        
        # Initialize translator
        self.translator = Translator()
        
        print("System initialized successfully!")
    
    def speech_to_text(self, audio_file_path):
        """Convert speech to text using Whisper"""
        try:
            # Use Whisper for transcription
            result = self.whisper_model.transcribe(audio_file_path, language="kn")  # kn for Kannada
            return result["text"]
        except Exception as e:
            print(f"Whisper ASR error: {e}")
            # Fallback to speech_recognition
            try:
                with sr.AudioFile(audio_file_path) as source:
                    audio = self.recognizer.record(source)
                    text = self.recognizer.recognize_google(audio, language="kn-IN")
                    return text
            except Exception as e2:
                print(f"Fallback ASR error: {e2}")
                return "ಆಡಿಯೋ ಗುರುತಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ"  # "Could not recognize audio" in Kannada
    
    def process_with_llm(self, text):
        """Process text with LLM"""
        try:
            # Check if the input is a translation request in English or Hindi
            translation_request = self.check_translation_request(text)
            if translation_request:
                return translation_request
            
            if self.llm_pipeline:
                # Simple response generation
                prompt = f"User: {text}\nAssistant:"
                response = self.llm_pipeline(prompt, max_length=len(prompt.split()) + 20, 
                                           num_return_sequences=1, pad_token_id=50256)
                generated_text = response[0]['generated_text']
                # Extract only the assistant's response
                assistant_response = generated_text.split("Assistant:")[-1].strip()
                return assistant_response if assistant_response else "ನಾನು ಅರ್ಥಮಾಡಿಕೊಂಡಿದ್ದೇನೆ"  # "I understand" in Kannada
            else:
                # Simple rule-based responses in Kannada
                responses = {
                    "ಹಲೋ": "ನಮಸ್ಕಾರ! ನೀವು ಹೇಗಿದ್ದೀರಿ?",
                    "hello": "ನಮಸ್ಕಾರ! ನೀವು ಹೇಗಿದ್ದೀರಿ?",
                    "ಹೇಗಿದ್ದೀರಿ": "ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ, ಧನ್ಯವಾದಗಳು!",
                    "how are you": "ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ, ಧನ್ಯವಾದಗಳು!",
                    "ಧನ್ಯವಾದ": "ಯಾವಾಗಲೂ ಸ್ವಾಗತ!",
                    "thank you": "ಯಾವಾಗಲೂ ಸ್ವಾಗತ!",
                    "ಹೆಸರು": "ನನ್ನ ಹೆಸರು ಕನ್ನಡ ಸಹಾಯಕ",
                    "name": "ನನ್ನ ಹೆಸರು ಕನ್ನಡ ಸಹಾಯಕ",
                }
                
                for key, value in responses.items():
                    if key in text:
                        return value
                
                return f"ನೀವು ಹೇಳಿದ್ದು: '{text}'. ನಾನು ಅರ್ಥಮಾಡಿಕೊಂಡಿದ್ದೇನೆ."
        except Exception as e:
            print(f"LLM processing error: {e}")
            return "ಕ್ಷಮಿಸಿ, ನಾನು ಅರ್ಥಮಾಡಿಕೊಳ್ಳಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ"  # "Sorry, I couldn't understand"
    
    def check_translation_request(self, text):
        """Check if the input is a translation request and handle it"""
        text_lower = text.lower()
        
        # English translation requests
        english_patterns = [
            "translate", "translation", "what does", "what is", "meaning of",
            "convert to kannada", "convert to tamil", "in kannada", "in tamil"
        ]
        
        # Hindi translation requests
        hindi_patterns = [
            "अनुवाद", "मतलब", "का अर्थ", "कन्नड़ में", "तमिल में", "translate करो"
        ]
        
        # Check for translation patterns
        is_translation_request = any(pattern in text_lower for pattern in english_patterns + hindi_patterns)
        
        if is_translation_request:
            try:
                # Extract the text to translate (simple extraction)
                if "translate" in text_lower:
                    # Find text after "translate"
                    parts = text.split("translate")
                    if len(parts) > 1:
                        text_to_translate = parts[1].strip()
                elif "meaning of" in text_lower:
                    parts = text.split("meaning of")
                    if len(parts) > 1:
                        text_to_translate = parts[1].strip()
                elif "what does" in text_lower and "mean" in text_lower:
                    # Extract text between "what does" and "mean"
                    start = text_lower.find("what does") + len("what does")
                    end = text_lower.find("mean")
                    text_to_translate = text[start:end].strip()
                else:
                    text_to_translate = text
                
                # Remove quotes if present
                text_to_translate = text_to_translate.strip('"\'')
                
                if text_to_translate:
                    # Translate to Kannada
                    translated = self.translator.translate(text_to_translate, dest='kn')
                    return f"'{text_to_translate}' ಇದರ ಅರ್ಥ: {translated.text}"
                
            except Exception as e:
                print(f"Translation error: {e}")
                return "ಕ್ಷಮಿಸಿ, ಅನುವಾದ ಮಾಡಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ"  # "Sorry, couldn't translate"
        
        return None
    
    def text_to_speech(self, text):
        """Convert text to speech using gTTS"""
        try:
            # Create TTS with Kannada language
            tts = gTTS(text=text, lang='kn', slow=False)
            
            # Save to temporary file
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
            tts.save(temp_file.name)
            
            return temp_file.name
        except Exception as e:
            print(f"TTS error: {e}")
            # Fallback to English TTS
            try:
                tts = gTTS(text="Sorry, Kannada TTS not available", lang='en', slow=False)
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
                tts.save(temp_file.name)
                return temp_file.name
            except:
                return None

# Initialize the system
asr_llm_tts = KannadaASRLLMTTS()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process_audio', methods=['POST'])
def process_audio():
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        audio_file = request.files['audio']
        
        # Save uploaded audio to temporary file
        temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        audio_file.save(temp_audio.name)
        
        # Step 1: Speech to Text
        print("Converting speech to text...")
        transcribed_text = asr_llm_tts.speech_to_text(temp_audio.name)
        print(f"Transcribed: {transcribed_text}")
        
        # Step 2: Process with LLM
        print("Processing with LLM...")
        llm_response = asr_llm_tts.process_with_llm(transcribed_text)
        print(f"LLM Response: {llm_response}")
        
        # Step 3: Text to Speech
        print("Converting response to speech...")
        tts_file = asr_llm_tts.text_to_speech(llm_response)
        
        # Clean up input file
        os.unlink(temp_audio.name)
        
        # Read TTS file and encode as base64
        audio_data = None
        if tts_file:
            with open(tts_file, 'rb') as f:
                audio_data = base64.b64encode(f.read()).decode('utf-8')
            os.unlink(tts_file)
        
        return jsonify({
            'transcribed_text': transcribed_text,
            'llm_response': llm_response,
            'audio_data': audio_data
        })
        
    except Exception as e:
        print(f"Error processing audio: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/text_to_speech', methods=['POST'])
def text_to_speech_endpoint():
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Generate TTS
        tts_file = asr_llm_tts.text_to_speech(text)
        
        if tts_file:
            with open(tts_file, 'rb') as f:
                audio_data = base64.b64encode(f.read()).decode('utf-8')
            os.unlink(tts_file)
            
            return jsonify({'audio_data': audio_data})
        else:
            return jsonify({'error': 'TTS generation failed'}), 500
            
    except Exception as e:
        print(f"Error in TTS endpoint: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Kannada ASR-LLM-TTS Web Application...")
    app.run(debug=True, host='0.0.0.0', port=5000)