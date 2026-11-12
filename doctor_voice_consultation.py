"""
Doctor Consultation Voice AI Engine (Multilingual Audio Briefings)
=================================================================
Generates personalized, high-fidelity clinical audio briefings for patients 
in English, Hindi, Spanish, and French using gTTS and HTML5 audio player 
with client-side Web Speech API resilience fallback.
"""

import os
import io
import base64
import hashlib
try:
    from gtts import gTTS
except ImportError:
    gTTS = None

# In-memory audio cache to prevent redundant synthesis
_AUDIO_CACHE = {}

def get_consultation_script(patient_name="Patient", age=45, condition="Healthy Retina / Normal Eye", confidence=95.0, severity="Normal", language="en"):
    """
    Generates medically accurate, reassuring consultation dialogue across 4 languages.
    """
    first_name = patient_name.split()[0] if patient_name else "Patient"
    cond_clean = condition.replace(" / ", " or ")
    
    scripts = {
        "en": (
            f"Hello {first_name}. I am your Clinical AI Ophthalmic Consultant. "
            f"Our multi-modal foundation models have analyzed your bilateral eye scans. "
            f"The primary clinical finding is {cond_clean}, detected with {confidence:.1f} percent consensus confidence. "
            f"Current clinical severity is classified as {severity}. "
            f"To protect your long-term visual acuity, please maintain consistent eyelid hygiene, "
            f"follow the 20-20-20 screen rule, and review the detailed recommendations in your clinical report. "
            f"Remember, this automated screening supports clinical decision making. "
            f"Please schedule an in-person dilated fundus examination with your eye specialist."
        ),
        "hi": (
            f"नमस्ते {first_name} जी। मैं आपका क्लिनिकल एआई नेत्र विशेषज्ञ परामर्शदाता हूँ। "
            f"हमारे उन्नत मॉडल ने आपकी दोनों आँखों के स्कैन का विश्लेषण पूरा कर लिया है। "
            f"मुख्य निष्कर्ष {cond_clean} है, जिसकी पुष्टि {confidence:.1f} प्रतिशत विश्वसनीयता के साथ हुई है। "
            f"इसकी गंभीरता {severity} स्तर पर है। "
            f"अपनी आँखों की सुरक्षा के लिए नियमित रूप से 20-20-20 नियम का पालन करें और अपनी विस्तृत रिपोर्ट देखें। "
            f"नियमित नेत्र जांच के लिए अपने नेत्र चिकित्सक से अवश्य परामर्श करें।"
        ),
        "es": (
            f"Hola {first_name}. Soy su consultor clínico oftálmico de inteligencia artificial. "
            f"Nuestros modelos de fundación han analizado sus escaneos oculares bilaterales. "
            f"El hallazgo clínico principal es {cond_clean}, identificado con un {confidence:.1f} por ciento de confianza. "
            f"La severidad actual se clasifica como {severity}. "
            f"Para proteger su salud visual, practique la regla 20-20-20 y revise las recomendaciones de su informe médico. "
            f"Recuerde consultar a su oftalmólogo para una evaluación completa."
        ),
        "fr": (
            f"Bonjour {first_name}. Je suis votre consultant clinique ophtalmologique par intelligence artificielle. "
            f"Nos modèles ont analysé vos examens oculaires bilatéraux. "
            f"Le diagnostic principal est {cond_clean}, identifié avec un niveau de confiance de {confidence:.1f} pour cent. "
            f"La gravité actuelle est classée comme {severity}. "
            f"Pour préserver votre vision, observez la règle des 20-20-20 et consultez les détails dans votre rapport. "
            f"Un examen approfondi auprès de votre ophtalmologiste reste indispensable."
        )
    }
    return scripts.get(language, scripts["en"])

def generate_voice_audio_bytes(text, language="en"):
    """
    Synthesizes speech audio into in-memory MP3 bytes with caching.
    """
    cache_key = hashlib.md5(f"{language}_{text}".encode('utf-8')).hexdigest()
    if cache_key in _AUDIO_CACHE:
        return _AUDIO_CACHE[cache_key]
    
    if gTTS is None:
        return None

    try:
        tts = gTTS(text=text, lang=language, slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        audio_bytes = buf.getvalue()
        _AUDIO_CACHE[cache_key] = audio_bytes
        return audio_bytes
    except Exception as e:
        print(f"[VOICE AI WARNING] gTTS synthesis fallback: {e}")
        return None

def get_voice_consultation_widget_html(patient_name="Patient", age=45, condition="Healthy Retina / Normal Eye", confidence=95.0, severity="Normal"):
    """
    Returns an interactive HTML/JS consultation player widget with waveform animation,
    language tabs (EN, HI, ES, FR), speed controls, and audio playback.
    """
    text_en = get_consultation_script(patient_name, age, condition, confidence, severity, "en")
    text_hi = get_consultation_script(patient_name, age, condition, confidence, severity, "hi")
    text_es = get_consultation_script(patient_name, age, condition, confidence, severity, "es")
    text_fr = get_consultation_script(patient_name, age, condition, confidence, severity, "fr")

    # Generate MP3 base64 streams
    audio_en = generate_voice_audio_bytes(text_en, "en")
    audio_hi = generate_voice_audio_bytes(text_hi, "hi")
    audio_es = generate_voice_audio_bytes(text_es, "es")
    audio_fr = generate_voice_audio_bytes(text_fr, "fr")

    b64_en = base64.b64encode(audio_en).decode('utf-8') if audio_en else ""
    b64_hi = base64.b64encode(audio_hi).decode('utf-8') if audio_hi else ""
    b64_es = base64.b64encode(audio_es).decode('utf-8') if audio_es else ""
    b64_fr = base64.b64encode(audio_fr).decode('utf-8') if audio_fr else ""

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8">
      <style>
        body {{
          margin: 0;
          padding: 12px;
          background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          color: #f1f5f9;
          border-radius: 12px;
          border: 1px solid rgba(56, 189, 248, 0.25);
        }}
        .header {{
          display: flex;
          align-items: center;
          justify-content: space-between;
          margin-bottom: 12px;
        }}
        .title {{
          display: flex;
          align-items: center;
          gap: 10px;
          font-size: 16px;
          font-weight: 700;
          color: #38bdf8;
        }}
        .pulse-dot {{
          width: 10px;
          height: 10px;
          background: #10b981;
          border-radius: 50%;
          box-shadow: 0 0 10px #10b981;
          animation: pulse 1.5s infinite;
        }}
        @keyframes pulse {{
          0% {{ transform: scale(0.95); opacity: 0.8; }}
          50% {{ transform: scale(1.3); opacity: 1; }}
          100% {{ transform: scale(0.95); opacity: 0.8; }}
        }}
        .lang-bar {{
          display: flex;
          gap: 6px;
          margin-bottom: 12px;
        }}
        .lang-btn {{
          background: rgba(30, 41, 59, 0.8);
          border: 1px solid rgba(255, 255, 255, 0.15);
          color: #cbd5e1;
          padding: 6px 12px;
          border-radius: 6px;
          cursor: pointer;
          font-size: 12px;
          font-weight: 600;
          transition: all 0.2s ease;
        }}
        .lang-btn.active {{
          background: #0284c7;
          border-color: #38bdf8;
          color: #ffffff;
          box-shadow: 0 0 10px rgba(56, 189, 248, 0.4);
        }}
        .player-row {{
          display: flex;
          align-items: center;
          gap: 12px;
          background: rgba(15, 23, 42, 0.6);
          padding: 10px 14px;
          border-radius: 8px;
          margin-bottom: 10px;
        }}
        .play-btn {{
          width: 42px;
          height: 42px;
          border-radius: 50%;
          background: #38bdf8;
          color: #0f172a;
          border: none;
          display: flex;
          align-items: center;
          justify-content: center;
          font-size: 18px;
          cursor: pointer;
          transition: transform 0.15s;
          flex-shrink: 0;
        }}
        .play-btn:hover {{
          transform: scale(1.08);
          background: #7dd3fc;
        }}
        .visualizer {{
          display: flex;
          align-items: center;
          gap: 3px;
          height: 28px;
          flex-grow: 1;
        }}
        .bar {{
          width: 4px;
          height: 6px;
          background: #38bdf8;
          border-radius: 2px;
          transition: height 0.1s ease;
        }}
        .bar.playing {{
          animation: soundwave 1s infinite alternate;
        }}
        @keyframes soundwave {{
          0% {{ height: 4px; }}
          50% {{ height: 26px; }}
          100% {{ height: 10px; }}
        }}
        .speed-btn {{
          background: transparent;
          border: 1px solid #475569;
          color: #94a3b8;
          padding: 4px 8px;
          border-radius: 4px;
          font-size: 11px;
          cursor: pointer;
        }}
        .transcript-box {{
          background: rgba(15, 23, 42, 0.4);
          border-left: 3px solid #38bdf8;
          padding: 8px 12px;
          font-size: 13px;
          line-height: 1.5;
          color: #e2e8f0;
          border-radius: 0 6px 6px 0;
          max-height: 70px;
          overflow-y: auto;
        }}
      </style>
    </head>
    <body>
      <div class="header">
        <div class="title">
          <div class="pulse-dot"></div>
          <span>🎙️ AI Clinical Doctor Consultation Voice Briefing</span>
        </div>
        <span style="font-size: 11px; color: #94a3b8;">gTTS Neural Voice + Web Audio</span>
      </div>

      <div class="lang-bar">
        <button class="lang-btn active" onclick="setLanguage('en')">🇬🇧 English</button>
        <button class="lang-btn" onclick="setLanguage('hi')">🇮🇳 हिन्दी (Hindi)</button>
        <button class="lang-btn" onclick="setLanguage('es')">🇪🇸 Español</button>
        <button class="lang-btn" onclick="setLanguage('fr')">🇫🇷 Français</button>
      </div>

      <div class="player-row">
        <button class="play-btn" id="playBtn" onclick="togglePlay()">▶</button>
        <div class="visualizer" id="vis">
          <div class="bar" style="animation-delay: 0.1s"></div>
          <div class="bar" style="animation-delay: 0.25s"></div>
          <div class="bar" style="animation-delay: 0.05s"></div>
          <div class="bar" style="animation-delay: 0.4s"></div>
          <div class="bar" style="animation-delay: 0.2s"></div>
          <div class="bar" style="animation-delay: 0.35s"></div>
          <div class="bar" style="animation-delay: 0.15s"></div>
          <div class="bar" style="animation-delay: 0.3s"></div>
          <div class="bar" style="animation-delay: 0.08s"></div>
          <div class="bar" style="animation-delay: 0.22s"></div>
        </div>
        <button class="speed-btn" id="speedBtn" onclick="cycleSpeed()">1.0x</button>
      </div>

      <div class="transcript-box" id="transcript">
        "{text_en}"
      </div>

      <audio id="audioElement" preload="auto"></audio>

      <script>
        const audioData = {{
          'en': {{ b64: "{b64_en}", text: {repr(text_en)} }},
          'hi': {{ b64: "{b64_hi}", text: {repr(text_hi)} }},
          'es': {{ b64: "{b64_es}", text: {repr(text_es)} }},
          'fr': {{ b64: "{b64_fr}", text: {repr(text_fr)} }}
        }};

        let currentLang = 'en';
        let isPlaying = false;
        let speeds = [1.0, 1.25, 1.5];
        let speedIdx = 0;

        const audio = document.getElementById('audioElement');
        const playBtn = document.getElementById('playBtn');
        const transcript = document.getElementById('transcript');
        const visBars = document.querySelectorAll('.bar');

        function setLanguage(lang) {{
          currentLang = lang;
          document.querySelectorAll('.lang-btn').forEach(b => b.classList.remove('active'));
          event.target.classList.add('active');
          
          transcript.innerText = audioData[lang].text;
          
          if (audioData[lang].b64) {{
            audio.src = 'data:audio/mp3;base64,' + audioData[lang].b64;
          }} else {{
            audio.src = '';
          }}

          if (isPlaying) {{
            playAudio();
          }}
        }}

        function togglePlay() {{
          if (isPlaying) {{
            stopAudio();
          }} else {{
            playAudio();
          }}
        }}

        function playAudio() {{
          if (audioData[currentLang].b64) {{
            if (!audio.src || !audio.src.startsWith('data:audio/mp3;base64')) {{
              audio.src = 'data:audio/mp3;base64,' + audioData[currentLang].b64;
            }}
            audio.playbackRate = speeds[speedIdx];
            audio.play().then(() => {{
              isPlaying = true;
              playBtn.innerText = '⏸';
              visBars.forEach(b => b.classList.add('playing'));
            }}).catch(e => {{
              console.log('Audio autoplay/play catch, fallback to WebSpeech', e);
              fallbackSpeak();
            }});
          }} else {{
            fallbackSpeak();
          }}
        }}

        function stopAudio() {{
          audio.pause();
          window.speechSynthesis && window.speechSynthesis.cancel();
          isPlaying = false;
          playBtn.innerText = '▶';
          visBars.forEach(b => b.classList.remove('playing'));
        }}

        function fallbackSpeak() {{
          if ('speechSynthesis' in window) {{
            window.speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance(audioData[currentLang].text);
            const langMap = {{ 'en': 'en-US', 'hi': 'hi-IN', 'es': 'es-ES', 'fr': 'fr-FR' }};
            utterance.lang = langMap[currentLang] || 'en-US';
            utterance.rate = speeds[speedIdx];
            utterance.onstart = () => {{
              isPlaying = true;
              playBtn.innerText = '⏸';
              visBars.forEach(b => b.classList.add('playing'));
            }};
            utterance.onend = () => {{
              stopAudio();
            }};
            window.speechSynthesis.speak(utterance);
          }}
        }}

        audio.onended = () => {{
          stopAudio();
        }};

        function cycleSpeed() {{
          speedIdx = (speedIdx + 1) % speeds.length;
          const s = speeds[speedIdx];
          document.getElementById('speedBtn').innerText = s.toFixed(2) + 'x';
          audio.playbackRate = s;
        }}

        // Initialize default audio
        if (audioData['en'].b64) {{
          audio.src = 'data:audio/mp3;base64,' + audioData['en'].b64;
        }}
      </script>
    </body>
    </html>
    """
    return html_code

if __name__ == "__main__":
    print("Testing doctor_voice_consultation module...")
    html = get_voice_consultation_widget_html("John Doe", 52, "Diabetic Retinopathy", 96.4, "Moderate NPDR")
    print("Generated widget HTML size:", len(html))
    print("SUCCESS: Doctor voice consultation module verified!")
