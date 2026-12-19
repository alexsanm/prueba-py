#!/usr/bin/env python3
import json
import time
import re
import argparse
import threading
from datetime import datetime
from collections import deque
import statistics
from llama_cpp import Llama

try:
    import RPi.GPIO as GPIO
    _HAS_GPIO = True
except ImportError:
    GPIO = None
    _HAS_GPIO = False


from flask import Flask, request, jsonify


class SmartHomeAssistant:
    """
    Asistente domótico local con LLM y control de pines GPIO en Raspberry Pi.
    Soporta comandos en cualquier idioma, consola interactiva e interfaz web
    con botones de marcha/paro y estado en tiempo real.
    """

    def __init__(self, model_path, n_gpu_layers=0, n_threads=4):
        print("Initializing Smart Home Assistant...")
        self._setup_performance_tracking()

        print(f"Loading model from: {model_path}")
        load_start = time.time()
        self.llm = Llama(
            model_path=model_path,
            n_ctx=1024,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            n_batch=256,
            use_mmap=True,
            f16_kv=True,
            seed=-1,
            verbose=False,
        )
        load_time = time.time() - load_start
        gpu_status = f"{n_gpu_layers} layers on GPU" if n_gpu_layers > 0 else "CPU mode"
        print(f"✅ Model loaded in {load_time:.2f} seconds ({gpu_status}, {n_threads} threads)")

        # Pines físicos (numeración BOARD) en Raspberry Pi 4
        self.gpio_devices = {
            'living_room_light': {'pin': 7,  'state': False, 'aliases': ['living room', 'main light', 'sala', 'luz sala']},
            'bedroom_light':     {'pin': 11, 'state': False, 'aliases': ['bedroom', 'dormitorio', 'cuarto', 'habitacion']},
            'kitchen_light':     {'pin': 13, 'state': False, 'aliases': ['kitchen', 'cocina', 'luz cocina']},
            'fan':               {'pin': 16, 'state': False, 'aliases': ['fan', 'air', 'ventilador', 'aire']},
            'heater':            {'pin': 18, 'state': False, 'aliases': ['heater', 'heat', 'calefactor', 'calefaccion']},
        }
        self._setup_gpio()

        self.context = {'temperature': 70}
        self.patterns = {
            'cold': ['cold', 'freezing', 'chilly', 'cool', 'frio', 'frío', 'helado'],
            'hot': ['hot', 'warm', 'sweating', 'boiling', 'calor', 'caliente'],
            'dark': ['dark', 'dim', "can't see", 'oscuro', 'oscura'],
            'bright': ['bright', 'blinding', 'too much light', 'mucha luz'],
        }

    def _setup_performance_tracking(self):
        self.performance_stats = {
            'token_speeds': deque(maxlen=100),
            'inference_latencies': deque(maxlen=100),
            'total_inferences': 0
        }

    def _setup_gpio(self):
        if not _HAS_GPIO:
            print("⚠️  RPi.GPIO not available. Simulation mode.")
            self.control_gpio = self._control_gpio_simulated
            return
        try:
            GPIO.setmode(GPIO.BOARD)
            GPIO.setwarnings(False)
            for device in self.gpio_devices.values():
                GPIO.setup(device['pin'], GPIO.OUT, initial=GPIO.LOW)
            print("✅ GPIO pins initialized.")
        except Exception as e:
            print(f"⚠️  GPIO Warning: {e}. Simulation mode.")
            self.control_gpio = self._control_gpio_simulated


    def _build_system_prompt(self):
        device_states = {name: ('ON' if conf['state'] else 'OFF') for name, conf in self.gpio_devices.items()}

        return f"""You are a multilingual smart home assistant. The user may write in ANY language (Spanish, English, French, etc.). Understand their intent regardless of the language, and translate it into the exact JSON format below using the English keys for intent and devices.

Current Context:
- Time of day: {self.get_time_context()}
- Temperature: {self.context['temperature']}°F
- Device States: {json.dumps(device_states)}

Available Intents:
- "turn_on": To turn specific devices on.
- "turn_off": To turn specific devices off.
- "increase_temp": To make the room warmer (turn heater on, fan off).
- "decrease_temp": To make the room cooler (turn fan on, heater off).
- "all_off": To turn all devices off.
- "status_check": To report the status of devices.
- "unknown": If the intent cannot be determined.

Available Devices: {list(self.gpio_devices.keys())}

Respond with ONLY a single JSON object. No extra text.

JSON format:
{{
  "intent": "intent_name",
  "devices": ["device_name_1"],
  "reasoning": "Brief explanation in the user's language.",
  "confidence": 0.95
}}

Example 1:
User: "Enciende la luz de la cocina y hace mucho calor"
JSON:
{{
  "intent": "turn_on",
  "devices": ["kitchen_light", "fan"],
  "reasoning": "El usuario pidió encender la luz de la cocina y mencionó calor.",
  "confidence": 0.90
}}

Example 2:
User: "Apaga todo que ya me voy"
JSON:
{{
  "intent": "all_off",
  "devices": {json.dumps(list(self.gpio_devices.keys()))},
  "reasoning": "El usuario quiere apagar todos los dispositivos.",
  "confidence": 0.95
}}
"""

    def _extract_json_from_response(self, text):
        try:
            obj = json.loads(text.strip())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

        decoder = JSONDecoder()
        idx = text.find('{')
        while idx != -1:
            try:
                obj, _ = decoder.raw_decode(text[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            idx = text.find('{', idx + 1)
        return None

    def understand_command(self, user_input):
        fast_result = self.fast_keyword_match(user_input)
        if fast_result['confidence'] >= 0.9:
            print(f"⚡ Fast match: {fast_result['intent']} (confidence: {fast_result['confidence']:.2f})")
            return fast_result

        print("🧠 Consulting LLM...")
        inference_start = time.time()
        prompt = f"{self._build_system_prompt()}\nUser: \"{user_input}\"\nJSON:\n"

        response = self.llm(
            prompt,
            max_tokens=256,
            temperature=0.4,
            top_p=0.9,
            repeat_penalty=1.15,
            stop=["\nUser:", "```"],
            echo=False
        )

        generation_time = time.time() - inference_start
        response_text = response['choices'][0]['text'].strip()
        if not response_text.endswith('}'):
            response_text += '}'

        usage = response.get('usage') or {}
        tokens_generated = usage.get('completion_tokens', 0)

        tokens_per_second = tokens_generated / generation_time if generation_time > 0 else 0
        self.performance_stats['token_speeds'].append(tokens_per_second)
        self.performance_stats['inference_latencies'].append(generation_time)
        self.performance_stats['total_inferences'] += 1
        print(f"⏱️  Inference: {generation_time*1000:.0f}ms | {tokens_per_second:.1f} tok/s")

        try:
            action = self._extract_json_from_response(response_text)
            if action:
                return action
            else:
                raise json.JSONDecodeError("No valid JSON found", response_text, 0)
        except (json.JSONDecodeError, KeyError) as e:
            print(f"❌ LLM Parse Error: {e}. Falling back to simple interpretation.")

            return self.fast_keyword_match(user_input, is_fallback=True)

    def fast_keyword_match(self, user_input, is_fallback=False):
        text = user_input.lower()
        confidence = 0.95 if not is_fallback else 0.55

        turn_on = any(w in text for w in ['turn on', 'switch on', 'enciende', 'prender', 'prende', 'activar', 'activa', 'marcha'])
        turn_off = any(w in text for w in ['turn off', 'switch off', 'kill', 'apaga', 'apagar', 'desactiva', 'paro'])

        if turn_on or turn_off:
            intent = "turn_on" if turn_on else "turn_off"
            devices_to_action = []

            for name, config in self.gpio_devices.items():
                if name.replace('_', ' ') in text or any(alias in text for alias in config['aliases']):
                    devices_to_action.append(name)

            if any(w in text for w in ['all', 'everything', 'todo', 'todos', 'todas']):
                devices_to_action = list(self.gpio_devices.keys())
                if intent == "turn_off":
                    intent = "all_off"
            elif ('the lights' in text or 'las luces' in text) and not devices_to_action:
                devices_to_action = [d for d in self.gpio_devices if 'light' in d]

            if devices_to_action:
                return {
                    "intent": intent,
                    "devices": list(set(devices_to_action)),
                    "confidence": confidence,
                    "reasoning": "Coincidencia directa por palabra clave."
                }

        if any(word in text for word in self.patterns['cold']):
            return {"intent": "increase_temp", "devices": ["heater"], "confidence": 0.85, "reasoning": "Usuario tiene frío."}
        if any(word in text for word in self.patterns['hot']):
            return {"intent": "decrease_temp", "devices": ["fan"], "confidence": 0.85, "reasoning": "Usuario tiene calor."}
        if any(word in text for word in self.patterns['dark']):
            return {"intent": "turn_on", "devices": ["living_room_light"], "confidence": 0.8, "reasoning": "Usuario menciona oscuridad."}

        return {"intent": "unknown", "devices": [], "confidence": 0.1, "reasoning": "Sin coincidencia."}

    def control_gpio(self, device, action):
        if device not in self.gpio_devices:
            return False
        pin = self.gpio_devices[device]['pin']
        is_on = (action == 'on')
        GPIO.output(pin, GPIO.HIGH if is_on else GPIO.LOW)
        self.gpio_devices[device]['state'] = is_on
        return True

    def _control_gpio_simulated(self, device, action):
        if device not in self.gpio_devices:
            return False
        is_on = (action == 'on')
        self.gpio_devices[device]['state'] = is_on
        print(f"[SIMULATED] Set {device} to {'ON' if is_on else 'OFF'}")
        return True

    def execute_command(self, action):
        if not isinstance(action, dict):
            return "No estoy seguro de lo que quisiste decir. ¿Podrías repetirlo de otra forma?"

        try:
                conf = float(action.get('confidence', 0))
        except (TypeError, ValueError):
                conf = 0.0

        if conf < 0.5:
            return "No estoy seguro de lo que quisiste decir..¿Podrías repetirlo de otra forma?"


        intent = action.get('intent', 'unknown')
        devices = action.get('devices', [])

        nombres_es = {
            'living_room_light': 'luz de la sala',
            'bedroom_light': 'luz del dormitorio',
            'kitchen_light': 'luz de la cocina',
            'fan': 'ventilador',
            'heater': 'calefactor'
        }

        responses = []
        if intent in ['turn_on', 'turn_off']:
            action_str = 'on' if intent == 'turn_on' else 'off'
            verbo_es = 'Encendido' if intent == 'turn_on' else 'Apagado'
            success = [nombres_es.get(d, d.replace('_', ' ')) for d in devices if self.control_gpio(d, action_str)]
            if success:
                responses.append(f"{verbo_es}: {', '.join(success)}.")
            else:
                responses.append("No encontré el dispositivo específico que mencionaste.")

        elif intent == 'increase_temp':
            self.control_gpio('heater', 'on')
            self.control_gpio('fan', 'off')
            responses.append("Calefactor encendido y ventilador apagado. Pronto estará más cálido.")

        elif intent == 'decrease_temp':
            self.control_gpio('fan', 'on')
            self.control_gpio('heater', 'off')
            responses.append("Ventilador encendido y calefactor apagado. Pronto refrescará.")

        elif intent == 'all_off':
            for device in self.gpio_devices:
                self.control_gpio(device, 'off')
            responses.append("Listo, he apagado todos los dispositivos.")

        elif intent == 'status_check':
            on_devices = [nombres_es.get(name, name.replace('_', ' ')) for name, conf in self.gpio_devices.items() if conf['state']]
            if on_devices:
                responses.append(f"Actualmente encendido: {', '.join(on_devices)}.")
            else:
                responses.append("Todo está apagado en este momento.")

        else:
            return f"Entendí la intención '{intent}', pero no puedo realizar esa acción."

        return " ".join(responses) if responses else "Lo siento, no pude completar esa solicitud."

    def get_time_context(self):
        hour = datetime.now().hour
        if 5 <= hour < 12:
            return "morning"
        if 12 <= hour < 17:
            return "afternoon"
        if 17 <= hour < 21:
            return "evening"
        return "night"

    def get_performance_summary(self):
        if not self.performance_stats['inference_latencies']:
            return "Sin datos de rendimiento aún."
        avg_latency = statistics.mean(self.performance_stats['inference_latencies']) * 1000
        avg_speed = statistics.mean(self.performance_stats['token_speeds'])
        return (
            f"📊 Rendimiento:\n"
            f"├─ Respuesta promedio: {avg_latency:.0f}ms\n"
            f"├─ Velocidad promedio: {avg_speed:.1f} tokens/seg\n"
            f"└─ Inferencias LLM totales: {self.performance_stats['total_inferences']}"
        )

    def cleanup(self):
        if not _HAS_GPIO:
            print("\nSimulación: no hay GPIO que limpiar.")
            return
        print("\nApagando y limpiando pines GPIO...")
        try:
            GPIO.cleanup()
            print("✅ Limpieza GPIO completada.")
        except Exception as e:
            print(f"⚠️  Error en limpieza GPIO: {e}")


# --- Flask API & Web UI ---
app = Flask(__name__)
assistant = None


@app.route('/')
def index():
    return """<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>EdgeAI Smart Home</title>
    <style>
        body { font-family: system-ui, -apple-system, sans-serif; background: #121212; color: #fff; max-width: 600px; margin: 20px auto; padding: 15px; }
        h1 { text-align: center; color: #4ade80; margin-bottom: 20px; }
        .card { background: #1e1e1e; border-radius: 10px; padding: 15px; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center; border-left: 6px solid #555; }
        .card.on { border-left-color: #4ade80; }
        .status { font-size: 0.85em; color: #aaa; margin-top: 4px; }
        .card.on .status { color: #4ade80; font-weight: bold; }
        .btn-group { display: flex; gap: 8px; }
        button { padding: 10px 14px; border: none; border-radius: 6px; cursor: pointer; font-weight: bold; font-size: 13px; }
        .btn-on { background: #22c55e; color: #000; }
        .btn-on:disabled { background: #14532d; color: #666; cursor: not-allowed; }
        .btn-off { background: #ef4444; color: #fff; }
        .btn-off:disabled { background: #7f1d1d; color: #888; cursor: not-allowed; }
        .chat-box { display: flex; gap: 8px; margin-top: 20px; }
        input { flex: 1; padding: 12px; border-radius: 6px; border: 1px solid #333; background: #222; color: #fff; font-size: 15px; }
        .btn-send { background: #3b82f6; color: #fff; }
        #log { margin-top: 15px; padding: 12px; background: #1a1a1a; border-radius: 6px; font-size: 14px; color: #93c5fd; min-height: 20px; border: 1px solid #2a2a2a; }
    </style>
</head>
<body>
    <h1>🏠 EdgeAI Raspberry Pi</h1>
    <div id="devices"></div>

    <div class="chat-box">
        <input type="text" id="cmdInput" placeholder="Escribe en cualquier idioma (ej. Enciende la cocina)..." onkeypress="if(event.key==='Enter') sendText()">
        <button class="btn-send" onclick="sendText()">Enviar</button>
    </div>
    <div id="log">Listo para recibir comandos...</div>

    <script>
        const etiquetas = {
            'living_room_light': '💡 LUZ DE LA SALA (Pin 7)',
            'bedroom_light': '🛏️ LUZ DEL DORMITORIO (Pin 11)',
            'kitchen_light': '🍳 LUZ DE LA COCINA (Pin 13)',
            'fan': '🌀 VENTILADOR (Pin 16)',
            'heater': '🔥 CALEFACTOR (Pin 18)'
        };

        async function loadStatus() {
            try {
                const res = await fetch('/status');
                const data = await res.json();
                const container = document.getElementById('devices');
                container.innerHTML = '';
                for (const [dev, state] of Object.entries(data.device_states)) {
                    const nombre = etiquetas[dev] || dev.replace(/_/g, ' ').toUpperCase();
                    container.innerHTML += `
                        <div class="card ${state ? 'on' : ''}">
                            <div>
                                <div><strong>${nombre}</strong></div>
                                <div class="status">${state ? '● MARCHA (ENCENDIDO)' : '○ PARO (APAGADO)'}</div>
                            </div>
                            <div class="btn-group">
                                <button class="btn-on" ${state ? 'disabled' : ''} onclick="controlDevice('${dev}', true)">Marcha</button>
                                <button class="btn-off" ${!state ? 'disabled' : ''} onclick="controlDevice('${dev}', false)">Paro</button>
                            </div>
                        </div>`;
                }
            } catch (e) {
                console.error(e);
            }
        }

        async function controlDevice(dev, turnOn) {
            const cmd = (turnOn ? 'turn on ' : 'turn off ') + dev.replace(/_/g, ' ');
            await sendCommand(cmd);
        }

        async function sendText() {
            const input = document.getElementById('cmdInput');
            if (!input.value.trim()) return;
            const text = input.value;
            input.value = '';
            await sendCommand(text);
        }

        async function sendCommand(text) {
            document.getElementById('log').innerText = '⏳ Procesando: "' + text + '"...';
            const res = await fetch('/command', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({text: text})
            });
            const data = await res.json();
            document.getElementById('log').innerText = '🤖 ' + data.response;
            loadStatus();
        }

        loadStatus();
        setInterval(loadStatus, 3000);
    </script>
</body>
</html>"""


@app.route('/command', methods=['POST'])
def process_command_api():
    if assistant is None:
        return jsonify({'error': 'Assistant not initialized'}), 503
    data = request.json
    if not data or 'text' not in data:
        return jsonify({'error': 'Request must be JSON with a "text" field.'}), 400

    user_input = data['text']
    action = assistant.understand_command(user_input)
    response_text = assistant.execute_command(action)

    return jsonify({
        'response': response_text,
        'action_taken': action,
        'device_states': {d: c['state'] for d, c in assistant.gpio_devices.items()}
    })
    if assistant is None:
        return jsonify({'error': 'Assistant not initialized'}), 503

@app.route('/status', methods=['GET'])
def get_status():
    if assistant is None:
        return jsonify({'error': 'Assistant not initialized'}), 503
    return jsonify({
        'device_states': {d: c['state'] for d, c in assistant.gpio_devices.items()},
        'performance': assistant.get_performance_summary(),
        'context': assistant.context
    })


def run_flask():
    try:
        from werkzeug.serving import run_simple
        run_simple('0.0.0.0', 5000, app)
    except ImportError:
        app.run(host='0.0.0.0', port=5000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Smart Home Assistant.")
    parser.add_argument(
        "--model",
        type=str,
        default="./model/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        help="Path to the GGUF model file."
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Number of CPU threads for the LLM."
    )
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=0,
        help="Number of layers to offload to the GPU. Set to 0 for CPU-only."
    )
    args = parser.parse_args()

    try:
        assistant = SmartHomeAssistant(
            model_path=args.model,
            n_threads=args.threads,
            n_gpu_layers=args.gpu_layers
        )

        flask_thread = threading.Thread(target=run_flask, daemon=True)
        flask_thread.start()

        print("\n\n🏠 Smart Home Assistant is Ready!")
        print("🗣️  Talk to it below, or use the Web UI at http://<your_ip>:5000")
        print("ℹ️  Type 'perf' for stats, 'status' for device states, or 'quit' to exit.\n")

        while True:
            user_input = input("You: ")
            if user_input.lower() in ['quit', 'exit']:
                break
            if user_input.lower() == 'perf':
                print(assistant.get_performance_summary())
                continue
            if user_input.lower() == 'status':
                print(json.dumps({d: c['state'] for d, c in assistant.gpio_devices.items()}, indent=2))
                continue

            start_time = time.time()
            action = assistant.understand_command(user_input)
            response = assistant.execute_command(action)
            total_time = (time.time() - start_time) * 1000

            print(f"\nAssistant: {response}")
            if action.get('reasoning'):
                print(f"Logic: {action['reasoning']} (Confidence: {action.get('confidence', 0):.2f})")
            print(f"[{total_time:.0f}ms]\n")

    except FileNotFoundError:
        print(f"❌ ERROR: Model file not found at '{args.model}'.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
    finally:
        if assistant:
            assistant.cleanup()
        print("Shutdown complete.")
