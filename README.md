# Kannada-ASR-LLM-TTS-Web-Application

A complete speech processing pipeline for Kannada language featuring:
- **ASR (Automatic Speech Recognition)**: Convert Kannada speech to text using Whisper
- **LLM (Large Language Model)**: Process and respond to text using local models
- **TTS (Text-to-Speech)**: Convert Kannada text back to speech using gTTS
- **Web Interface**: Interactive web application with audio recording and playback

## Features

### 🎤 Speech Recognition
- **Primary**: OpenAI Whisper model with Kannada support
- **Fallback**: Google Speech Recognition API
- Real-time audio recording from microphone
- Audio file upload support (WAV, MP3, etc.)

### 🧠 Language Processing
- Local LLM processing using Transformers
- Kannada language understanding and response generation
- Rule-based fallback responses in Kannada
- Context-aware conversation handling

### 🔊 Text-to-Speech
- Google Text-to-Speech (gTTS) with Kannada support
- High-quality audio generation
- Automatic audio playback in web interface

### 🌐 Web Interface
- Modern, responsive design
- Real-time audio recording
- File upload functionality
- Audio playback controls
- Kannada text display with proper fonts
- Loading indicators and status messages

## Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install system dependencies (if needed):**
   ```bash
   # For audio processing (Ubuntu/Debian)
   sudo apt-get install ffmpeg portaudio19-dev

   # For macOS
   brew install ffmpeg portaudio
   ```

## Usage

1. **Start the application:**
   ```bash
   python app.py
   ```

2. **Open your browser and navigate to:**
   ```
   http://localhost:5000
   ```

3. **Use the application:**
   - **Voice Recording**: Click "Start Recording" to record your voice in Kannada
   - **File Upload**: Upload pre-recorded audio files
   - **Text Input**: Type text directly for TTS conversion
   - **Results**: View transcriptions, AI responses, and listen to generated speech

## API Endpoints

### POST /process_audio
Process uploaded audio through the complete ASR-LLM-TTS pipeline.

**Request:**
- Multipart form data with 'audio' file

**Response:**
```json
{
  "transcribed_text": "ನಮಸ್ಕಾರ",
  "llm_response": "ನಮಸ್ಕಾರ! ನೀವು ಹೇಗಿದ್ದೀರಿ?",
  "audio_data": "base64_encoded_audio"
}
```

### POST /text_to_speech
Convert text to speech.

**Request:**
```json
{
  "text": "ನಮಸ್ಕಾರ"
}
```

**Response:**
```json
{
  "audio_data": "base64_encoded_audio"
}
```

## Technical Architecture

### ASR Component
- **Whisper Model**: OpenAI's Whisper base model with multilingual support
- **Language**: Kannada (kn) language code
- **Fallback**: Google Speech Recognition for additional reliability

### LLM Component
- **Model**: Microsoft DialoGPT-small for lightweight local processing
- **Fallback**: Rule-based responses in Kannada
- **Processing**: Context-aware text generation

### TTS Component
- **Engine**: Google Text-to-Speech (gTTS)
- **Language**: Kannada (kn) language support
- **Output**: MP3 format audio files

### Web Framework
- **Backend**: Flask with CORS support
- **Frontend**: Vanilla HTML/CSS/JavaScript
- **Audio**: Web Audio API for recording
- **UI**: Modern responsive design with Kannada font support

## Supported Languages

While the system is optimized for Kannada, it can be easily adapted for other Indian languages:

- **Tamil**: Change language codes to 'ta' and 'ta-IN'
- **Telugu**: Change language codes to 'te' and 'te-IN'
- **Malayalam**: Change language codes to 'ml' and 'ml-IN'
- **Bengali**: Change language codes to 'bn' and 'bn-IN'

## Customization

### Adding New Languages
1. Update language codes in `speech_to_text()` method
2. Modify rule-based responses in `process_with_llm()`
3. Update TTS language in `text_to_speech()`
4. Adjust UI text and fonts as needed

### Improving LLM Responses
1. Replace DialoGPT with larger multilingual models
2. Add fine-tuned models for specific languages
3. Implement retrieval-augmented generation (RAG)
4. Add conversation memory and context

### Enhancing Audio Quality
1. Use higher quality Whisper models (small, medium, large)
2. Implement noise reduction preprocessing
3. Add audio format conversion
4. Optimize audio compression

## Troubleshooting

### Common Issues

1. **Microphone Access Denied**
   - Ensure browser permissions for microphone access
   - Use HTTPS for production deployment

2. **Audio Processing Errors**
   - Check audio file formats (WAV, MP3 supported)
   - Verify ffmpeg installation

3. **Model Loading Issues**
   - Ensure sufficient RAM for model loading
   - Check internet connection for initial model downloads

4. **TTS Not Working**
   - Verify internet connection for gTTS
   - Check language code compatibility

### Performance Optimization

1. **Model Caching**: Models are loaded once at startup
2. **Audio Processing**: Temporary files are cleaned up automatically
3. **Memory Management**: Use smaller models for resource-constrained environments
4. **Batch Processing**: Process multiple requests efficiently

## Future Enhancements

- [ ] Offline TTS using local models
- [ ] Real-time streaming ASR
- [ ] Multi-speaker support
- [ ] Conversation history
- [ ] Custom voice training
- [ ] Mobile app development
- [ ] Docker containerization
- [ ] Cloud deployment options

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.
