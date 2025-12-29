/*
 * Copyright 2025 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Qwen3-Omni Bidirectional Streaming Chatbot JavaScript

let isProcessing = false;
let socket = null;
let currentAgentMessageContainer = null;
let isRecording = false;
let audioStream = null;
let audioContext = null;
let audioWorklet = null;
let liveSessionActive = false;
let currentTranscription = '';
let audioBuffer = [];
let sessionFullyReady = false;
let currentSessionId = null;

// VAD (Voice Activity Detection) settings
const VAD_BASE_THRESHOLD = 0.01; // Lowered for better sensitivity to quiet input
const VAD_SILENCE_DURATION = 1500;  // 1.5s for turn-taking
const VAD_GRACE_PERIOD = 400;       // Reduced grace period
const MAX_RECORDING_DURATION = 20000; // 20s to match UI
const MAX_AUDIO_SIZE_BYTES = 640000;
const NOISE_ADAPTATION_RATE = 0.05;
const NOISE_FLOOR_MULTIPLIER = 1.8;  // Lowered slightly to be more sensitive to speech
let noiseFloor = 0.01;
let totalAudioBytes = 0;  // Track total audio size for size guard
let lastVoiceTime = 0;    // Last time voice was detected
let hasDetectedVoice = false;  // Whether we've heard any speech
let recordingStartTime = 0;  // When recording started (for grace period)

// For agent audio playback
let agentAudioContext = null;
let agentAudioQueue = [];
let isPlayingAgentAudio = false;
let nextPlayTime = 0;
let speakingIndicator = null;

// Recording timer
let recordingTimerInterval = null;

// Generate unique session ID
function generateSessionId() {
    return 'session-' + Date.now() + '-' + Math.random().toString(36).substr(2, 9);
}

// Initialize WebSocket connection
function initWebSocket() {
    socket = io({
        transports: ['websocket', 'polling']
    });

    socket.on('connect', function() {
        console.log('[DEBUG WEBSOCKET] Connected to server');
        updateStreamInfo('connected', 'Stream: Connected');
        // Generate new session ID on connect
        currentSessionId = generateSessionId();
        console.log('[DEBUG] New session ID:', currentSessionId);
    });

    socket.on('disconnect', function() {
        console.log('[DEBUG WEBSOCKET] Disconnected from server');
        updateStreamInfo('disconnected', 'Stream: Disconnected');
    });

    socket.on('message', function(data) {
        handleMessage(data);
    });

    socket.on('connect_error', function(error) {
        console.error('[DEBUG WEBSOCKET] Connection error:', error);
        updateStreamInfo('error', 'Stream: Error');
    });

    socket.on('live_transcription', function(data) {
        handleLiveTranscription(data);
    });

    // Listen for streaming tokens
    socket.on('stream_token', function(data) {
        console.log('[DEBUG SOCKET] Received stream_token event');
        handleStreamToken(data);
    });

    // Listen for stream completion
    socket.on('stream_complete', function(data) {
        console.log('[DEBUG SOCKET] Received stream_complete event, session:', data.session_id);
        handleStreamComplete(data);
    });

    // Listen for interruption confirmation
    socket.on('stream_interrupted', function(data) {
        console.log('[DEBUG] Stream interrupted:', data);
        handleStreamInterrupted(data);
    });

    // Listen for agent audio chunks
    socket.on('play_reasoning_audio', function(data) {
        if (!currentAgentMessageContainer) {
            currentAgentMessageContainer = createAgentMessageContainer();
        }
        addStepToContainer(currentAgentMessageContainer, 'reasoning', data.message);
        showSpeakingIndicator(true);
        handleAgentAudioChunk(data, true);
    });

    socket.on('agent_audio_chunk', function(data) {
        handleAgentAudioChunk(data, false);
    });

    socket.on('agent_audio_end', function() {
        console.log('[DEBUG TTS] Agent audio stream ended');
        showSpeakingIndicator(false);
    });

    socket.on('live_session_ready', function() {
        console.log('[DEBUG LIVE] Session fully ready, flushing buffered audio');
        sessionFullyReady = true;

        console.log(`[DEBUG LIVE] Flushing ${audioBuffer.length} buffered audio chunks`);
        for (const bufferedChunk of audioBuffer) {
            socket.emit('audio_stream_chunk', { audio: bufferedChunk });
        }
        audioBuffer = [];
    });
}

function updateStreamInfo(status, text) {
    const streamInfo = document.getElementById('streamInfo');
    if (streamInfo) {
        streamInfo.textContent = text;
        streamInfo.className = 'stream-info ' + status;
    }
}

function showSpeakingIndicator(isSpeaking) {
    if (isSpeaking) {
        if (!speakingIndicator) {
            speakingIndicator = document.createElement('span');
            speakingIndicator.className = 'speaking-indicator';
            speakingIndicator.textContent = ' 🔊';
            const reasoningSteps = currentAgentMessageContainer?.querySelectorAll('.step-reasoning');
            if (reasoningSteps && reasoningSteps.length > 0) {
                reasoningSteps[reasoningSteps.length - 1].appendChild(speakingIndicator);
            }
        }
    } else {
        if (speakingIndicator) {
            speakingIndicator.remove();
            speakingIndicator = null;
        }
    }
}

// Create agent message container for streaming
function createAgentMessageContainer() {
    const chatContainer = document.getElementById('chatContainer');

    const messageDiv = document.createElement('div');
    messageDiv.className = 'message agent-steps';

    const stepsContainer = document.createElement('div');
    stepsContainer.className = 'agent-steps-container';

    const timestampDiv = document.createElement('div');
    timestampDiv.className = 'timestamp';
    timestampDiv.textContent = new Date().toLocaleTimeString();

    messageDiv.appendChild(stepsContainer);
    messageDiv.appendChild(timestampDiv);
    chatContainer.appendChild(messageDiv);

    chatContainer.scrollTop = chatContainer.scrollHeight;

    return stepsContainer;
}

// Add step to container
function addStepToContainer(container, type, message) {
    const stepDiv = document.createElement('div');
    stepDiv.className = `step step-${type}`;

    const iconSpan = document.createElement('span');
    iconSpan.className = 'step-icon';
    iconSpan.textContent = getStepIcon(type);

    const contentSpan = document.createElement('span');
    contentSpan.className = 'step-content';
    contentSpan.textContent = message;

    stepDiv.appendChild(iconSpan);
    stepDiv.appendChild(contentSpan);
    container.appendChild(stepDiv);

    const chatContainer = document.getElementById('chatContainer');
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

function getStepIcon(type) {
    const icons = {
        'status': '⚙️',
        'reasoning': '💭',
        'text': '💬',
        'function_call': '🔧',
        'error': '❌',
        'complete': '✅',
        'interrupted': '⏹️'
    };
    return icons[type] || '•';
}

// Handle streaming tokens
function handleStreamToken(data) {
    console.log('[DEBUG] Stream token:', data.token);

    // CRITICAL FIX: Prevent duplicate containers when session resumes
    // Only create new container if we don't have one OR if the current one is completed
    if (!currentAgentMessageContainer) {
        console.log('[DEBUG] Creating new agent message container');
        currentAgentMessageContainer = createAgentMessageContainer();
    } else {
        console.log('[DEBUG] Reusing existing agent message container');
    }

    // Find or create text content step
    let textStep = currentAgentMessageContainer.querySelector('.step-text');
    if (!textStep) {
        const stepDiv = document.createElement('div');
        stepDiv.className = 'step step-text';

        const iconSpan = document.createElement('span');
        iconSpan.className = 'step-icon';
        iconSpan.textContent = '💬';

        const contentSpan = document.createElement('span');
        contentSpan.className = 'step-content';
        contentSpan.textContent = '';

        stepDiv.appendChild(iconSpan);
        stepDiv.appendChild(contentSpan);
        currentAgentMessageContainer.appendChild(stepDiv);
        textStep = stepDiv;
    }

    // Append token to content
    const contentSpan = textStep.querySelector('.step-content');
    contentSpan.textContent += data.token;

    const chatContainer = document.getElementById('chatContainer');
    chatContainer.scrollTop = chatContainer.scrollHeight;

    updateStreamInfo('streaming', 'Stream: Receiving');
}

// Handle stream completion
function handleStreamComplete(data) {
    console.log('[DEBUG] Stream complete');

    isProcessing = false;
    waitingForResponse = false;
    document.getElementById('typingIndicator').classList.remove('active');
    document.getElementById('statusInfo').textContent = 'Ready';
    document.getElementById('queryInput').disabled = false;
    document.getElementById('sendButton').disabled = false;
    document.getElementById('interruptBtn').style.display = 'none';

    if (currentAgentMessageContainer) {
        addStepToContainer(currentAgentMessageContainer, 'complete', 'Response complete');
    }
    currentAgentMessageContainer = null;

    updateStreamInfo('connected', 'Stream: Connected');
    waitingForResponse = false;

    // Resume listening if mic is still active (continuous mode)
    // Wait for agent audio to finish playing before resuming
    if (isRecording && !liveSessionActive) {
        const resumeListening = () => {
            if (isPlayingAgentAudio) {
                // Still playing audio, wait and check again
                console.log('[DEBUG LIVE] Agent audio still playing, waiting...');
                setTimeout(resumeListening, 500);
                return;
            }
            // Add extra delay after audio finishes to avoid echo
            setTimeout(() => {
                if (!isRecording || liveSessionActive) return; // State changed
                lastVoiceTime = Date.now();
                hasDetectedVoice = false;
                recordingStartTime = Date.now();  // Reset grace period
                totalAudioBytes = 0;
                noiseFloor = 0.01;  // Reset adaptive noise floor
                audioBuffer = [];
                sessionFullyReady = false;  // CRITICAL FIX: Reset session state
                socket.emit('start_live_session', { session_id: currentSessionId });
                liveSessionActive = true;
                updateTranscriptionText('Listening...');
                console.log('[DEBUG LIVE] Response complete, resuming listening');
            }, 500); // 500ms extra delay after audio stops
        };
        resumeListening();
    }
}

// Handle stream interruption
function handleStreamInterrupted(data) {
    console.log('[DEBUG] Stream interrupted by user');

    isProcessing = false;
    waitingForResponse = false;

    document.getElementById('typingIndicator').classList.remove('active');
    document.getElementById('statusInfo').textContent = 'Interrupted';
    document.getElementById('queryInput').disabled = false;
    document.getElementById('sendButton').disabled = false;
    document.getElementById('interruptBtn').style.display = 'none';

    if (currentAgentMessageContainer) {
        addStepToContainer(currentAgentMessageContainer, 'interrupted', 'Response interrupted');
    }
    currentAgentMessageContainer = null;

    updateStreamInfo('connected', 'Stream: Connected');

    // Clear any pending audio
    agentAudioQueue = [];
    isPlayingAgentAudio = false;

    // Resume listening if mic is still active (continuous mode)
    // Add delay to avoid picking up echo
    if (isRecording && !liveSessionActive) {
        setTimeout(() => {
            if (!isRecording || liveSessionActive) return; // State changed
            lastVoiceTime = Date.now();
            hasDetectedVoice = false;
            recordingStartTime = Date.now();  // Reset grace period
            totalAudioBytes = 0;
            noiseFloor = 0.01;  // Reset adaptive noise floor
            audioBuffer = [];
            sessionFullyReady = false;  // CRITICAL FIX: Reset session state
            socket.emit('start_live_session', { session_id: currentSessionId });
            liveSessionActive = true;
            updateTranscriptionText('Listening...');
            console.log('[DEBUG LIVE] Interrupted, resuming listening');
        }, 500); // 500ms delay
    }
}

// Handle incoming messages from the server
function handleMessage(data) {
    console.log('[DEBUG] Received message:', data.type, data.message);
    const chatContainer = document.getElementById('chatContainer');
    const typingIndicator = document.getElementById('typingIndicator');

    if (data.type === 'keepalive') {
        return;
    }

    if (data.type === 'ready') {
        currentAgentMessageContainer = null;
        const statusInfo = document.getElementById('statusInfo');
        isProcessing = false;
        typingIndicator.classList.remove('active');
        statusInfo.textContent = 'Ready';
        document.getElementById('queryInput').disabled = false;
        document.getElementById('sendButton').disabled = false;
        document.getElementById('interruptBtn').style.display = 'none';
        return;
    }

    if (['status', 'reasoning', 'function_call', 'error', 'complete'].includes(data.type)) {
        if (!currentAgentMessageContainer) {
            currentAgentMessageContainer = createAgentMessageContainer();
        }
        addStepToContainer(currentAgentMessageContainer, data.type, data.message);
    } else {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${data.type}`;

        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        contentDiv.textContent = data.message;

        const timestampDiv = document.createElement('div');
        timestampDiv.className = 'timestamp';
        timestampDiv.textContent = new Date().toLocaleTimeString();

        messageDiv.appendChild(contentDiv);
        messageDiv.appendChild(timestampDiv);
        chatContainer.appendChild(messageDiv);

        chatContainer.scrollTop = chatContainer.scrollHeight;
    }

    const statusInfo = document.getElementById('statusInfo');
    if (data.type === 'complete' || data.type === 'error') {
        isProcessing = false;
        typingIndicator.classList.remove('active');
        statusInfo.textContent = 'Ready';
        document.getElementById('queryInput').disabled = false;
        document.getElementById('sendButton').disabled = false;
        document.getElementById('interruptBtn').style.display = 'none';
        currentAgentMessageContainer = null;

        // CRITICAL FIX: Reset live session state on error
        // This prevents "listening..." state from getting stuck
        if (data.type === 'error' && liveSessionActive) {
            console.log('[DEBUG ERROR] Error occurred during live session, resetting state');
            liveSessionActive = false;

            // Stop recording if active
            if (isRecording) {
                stopRecording(true); // Force full stop
            }

            // Hide transcription overlay
            document.getElementById('liveTranscriptionOverlay').classList.remove('active');

            // Reset VAD state
            lastVoiceTime = 0;
            hasDetectedVoice = false;
            recordingStartTime = 0;
            totalAudioBytes = 0;
            audioBuffer = [];
        }
    } else if (data.type === 'status') {
        statusInfo.textContent = data.message;
    }
}

// Send query to the server via WebSocket
function sendQuery() {
    const input = document.getElementById('queryInput');
    const query = input.value.trim();

    if (!query) {
        return;
    }

    if (!socket || !socket.connected) {
        alert('Not connected to server. Please refresh the page.');
        return;
    }

    // If currently processing, this acts as an interrupt + new query
    if (isProcessing) {
        console.log('[DEBUG] Interrupting current stream with new query');
        socket.emit('interrupt', { session_id: currentSessionId });
    }

    isProcessing = true;

    // Add user message to chat
    const chatContainer = document.getElementById('chatContainer');
    const userMessageDiv = document.createElement('div');
    userMessageDiv.className = 'message user';
    userMessageDiv.innerHTML = `
        <div class="message-content">${escapeHtml(query)}</div>
        <div class="timestamp">${new Date().toLocaleTimeString()}</div>
    `;
    chatContainer.appendChild(userMessageDiv);

    currentAgentMessageContainer = null;

    // Show typing indicator and interrupt button
    const typingIndicator = document.getElementById('typingIndicator');
    typingIndicator.classList.add('active');
    document.getElementById('interruptBtn').style.display = 'block';

    // Clear input and disable it
    input.value = '';
    input.disabled = true;
    document.getElementById('sendButton').disabled = true;

    document.getElementById('statusInfo').textContent = 'Generating...';
    updateStreamInfo('streaming', 'Stream: Sending');

    chatContainer.scrollTop = chatContainer.scrollHeight;

    // Send query via WebSocket with session ID
    console.log('[DEBUG] Sending query via WebSocket:', query);

    // Initialize audio context to unlock autoplay
    initAgentAudio();

    socket.emit('query', {
        query: query,
        session_id: currentSessionId
    });
}

// Interrupt current generation
function interruptGeneration() {
    if (!isProcessing) return;

    console.log('[DEBUG] User requested interrupt');
    socket.emit('interrupt', { session_id: currentSessionId });

    document.getElementById('statusInfo').textContent = 'Interrupting...';
}

// Escape HTML to prevent XSS
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Handle Enter key press
document.addEventListener('DOMContentLoaded', function() {
    document.getElementById('queryInput').addEventListener('keypress', function(event) {
        if (event.key === 'Enter') {
            sendQuery();
        }
    });
});

// Initialize WebSocket when page loads
window.addEventListener('load', function() {
    initWebSocket();
});

// Close WebSocket when page unloads
window.addEventListener('beforeunload', function() {
    if (socket) {
        socket.disconnect();
    }
    if (audioStream) {
        audioStream.getTracks().forEach(track => track.stop());
    }
});

// Handle live transcription updates
function handleLiveTranscription(data) {
    const text = data.text;
    const isPartial = data.is_partial;

    console.log(`[DEBUG LIVE] Transcription: ${text} (partial: ${isPartial})`);

    const transcriptionDiv = document.getElementById('liveTranscriptionText');
    if (transcriptionDiv) {
        transcriptionDiv.textContent = text;
        if (!isPartial) {
            console.log(`[DEBUG LIVE] Final transcription: "${text}"`);
        }
    }
}

// Audio streaming functions with WebRTC
async function toggleRecording() {
    console.log('[DEBUG LIVE] toggleRecording called, isRecording:', isRecording);
    if (isRecording) {
        // User clicked to stop - full stop (turn off mic)
        console.log('[DEBUG LIVE] Calling stopRecording with fullStop=true');
        await stopRecording(true);
    } else {
        console.log('[DEBUG LIVE] Calling startRecording');
        await startRecording();
    }
}

async function startRecording() {
    try {
        console.log('[DEBUG LIVE] Starting live recording with WebRTC');

        // Initialize audio playback context to unlock autoplay
        initAgentAudio();

        // Check socket connection
        if (!socket || !socket.connected) {
            alert('Not connected to server. Please refresh the page.');
            return;
        }

        // Ensure we have a session ID
        if (!currentSessionId) {
            currentSessionId = generateSessionId();
            console.log('[DEBUG LIVE] Generated new session ID:', currentSessionId);
        }

        console.log('[DEBUG LIVE] Using session ID:', currentSessionId);

        audioStream = await navigator.mediaDevices.getUserMedia({
            audio: {
                channelCount: 1,
                sampleRate: 16000,
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true
            }
        });

        audioContext = new (window.AudioContext || window.webkitAudioContext)({
            sampleRate: 16000
        });

        // CRITICAL FIX: Ensure context is running (fixes silent audio issue)
        if (audioContext.state === 'suspended') {
            await audioContext.resume();
            console.log('[DEBUG LIVE] AudioContext resumed explicitely');
        }

        const source = audioContext.createMediaStreamSource(audioStream);

        const bufferSize = 4096;
        const processor = audioContext.createScriptProcessor(bufferSize, 1, 1);

        processor.onaudioprocess = (e) => {
            if (!isRecording || !liveSessionActive) return;

            const inputData = e.inputBuffer.getChannelData(0);

            // Calculate RMS for VAD
            let sum = 0;
            let allZeros = true;
            for (let i = 0; i < inputData.length; i++) {
                sum += inputData[i] * inputData[i];
                if (inputData[i] !== 0) allZeros = false;
            }
            const rms = Math.sqrt(sum / inputData.length);

            // DEBUG: Warn if completely silent stream
            if (allZeros && Math.random() < 0.05) { // Sample warnings
                console.warn('[DEBUG LIVE] Warning: Audio input is purely zeros (silence). check microphone.');
            }

            // Adaptive noise floor tracking
            // During initial silence (before voice detected), adapt noise floor
            if (!hasDetectedVoice || rms < noiseFloor * 1.5) {
                noiseFloor = noiseFloor * (1 - NOISE_ADAPTATION_RATE) +
                            rms * NOISE_ADAPTATION_RATE;
            }

            // Adaptive threshold based on noise floor
            const adaptiveThreshold = Math.max(
                noiseFloor * NOISE_FLOOR_MULTIPLIER,
                VAD_BASE_THRESHOLD  // Minimum threshold
            );

            // Voice activity detection with adaptive threshold
            const isVoice = rms > adaptiveThreshold;
            const timeSinceStart = Date.now() - recordingStartTime;

            if (isVoice) {
                lastVoiceTime = Date.now();
                hasDetectedVoice = true;
                updateVadIndicator('speaking');
            } else {
                updateVadIndicator('listening');

                // Auto-send after silence (only if we detected voice first AND past grace period)
                if (hasDetectedVoice &&
                    timeSinceStart > VAD_GRACE_PERIOD &&
                    (Date.now() - lastVoiceTime) > VAD_SILENCE_DURATION) {
                    console.log('[DEBUG VAD] Silence detected after speech, auto-sending');
                    stopRecording();
                    return;
                }
            }

            // Force stop if max duration reached
            if (timeSinceStart > MAX_RECORDING_DURATION) {
                console.log('[DEBUG VAD] Max recording duration reached, auto-sending');
                stopRecording();
                return;
            }

            // Convert to PCM
            const pcmData = new Int16Array(inputData.length);
            for (let i = 0; i < inputData.length; i++) {
                const s = Math.max(-1, Math.min(1, inputData[i]));
                pcmData[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
            }

            const base64Audio = arrayBufferToBase64(pcmData.buffer);
            const chunkBytes = pcmData.buffer.byteLength;
            totalAudioBytes += chunkBytes;

            // Safety check for max audio size
            if (totalAudioBytes >= MAX_AUDIO_SIZE_BYTES) {
                console.log('[DEBUG LIVE] Max audio size reached, auto-sending');
                stopRecording();
                return;
            }

            if (!sessionFullyReady) {
                audioBuffer.push(base64Audio);
                if (audioBuffer.length % 20 === 0) {
                    console.log(`[DEBUG LIVE] Buffering audio chunk #${audioBuffer.length}`);
                }
            } else {
                socket.emit('audio_stream_chunk', { audio: base64Audio });
            }
        };

        source.connect(processor);
        processor.connect(audioContext.destination);

        audioWorklet = processor;
        isRecording = true;
        audioBuffer = [];
        sessionFullyReady = false;
        totalAudioBytes = 0;
        noiseFloor = 0.01;  // Reset adaptive noise floor
        lastVoiceTime = Date.now();
        hasDetectedVoice = false;
        recordingStartTime = Date.now();

        socket.emit('start_live_session', { session_id: currentSessionId });
        liveSessionActive = true;
        currentTranscription = '';

        document.getElementById('micButton').classList.add('recording');
        document.getElementById('recordingIndicator').classList.add('active');
        document.getElementById('liveTranscriptionOverlay').classList.add('active');
        document.getElementById('queryInput').disabled = true;
        document.getElementById('sendButton').disabled = true;

        updateTranscriptionText('Listening...');
        startTimer();

        console.log('[DEBUG LIVE] Started live recording - click mic to stop and send');

    } catch (error) {
        console.error('Error starting recording:', error);
        alert('Could not access microphone. Please check permissions.');
    }
}

// Update VAD visual indicator
function updateVadIndicator(state) {
    const indicator = document.getElementById('vadIndicator');
    if (indicator) {
        if (state === 'speaking') {
            indicator.textContent = 'Speaking...';
            indicator.className = 'vad-indicator speaking';
        } else {
            indicator.textContent = 'Listening...';
            indicator.className = 'vad-indicator listening';
        }
    }
}

// Update transcription text display
function updateTranscriptionText(text) {
    const transcriptionDiv = document.getElementById('liveTranscriptionText');
    if (transcriptionDiv) {
        transcriptionDiv.textContent = text;
    }
}

// Timer functions
function startTimer() {
    const timerElement = document.getElementById('recordingTimer');
    let timeLeft = MAX_RECORDING_DURATION / 1000; // 20 seconds

    if (timerElement) {
        timerElement.textContent = timeLeft + 's remaining';
    }

    if (recordingTimerInterval) {
        clearInterval(recordingTimerInterval);
    }

    recordingTimerInterval = setInterval(() => {
        timeLeft--;
        if (timerElement) {
            timerElement.textContent = timeLeft + 's remaining';
        }

        if (timeLeft <= 0) {
            stopTimer();
            // Timer checks are visual, actual stop happens via MAX_RECORDING_DURATION check in audioprocess
        }
    }, 1000);
}

function stopTimer() {
    if (recordingTimerInterval) {
        clearInterval(recordingTimerInterval);
        recordingTimerInterval = null;
    }
    const timerElement = document.getElementById('recordingTimer');
    if (timerElement) {
        timerElement.textContent = (MAX_RECORDING_DURATION / 1000) + 's remaining';
    }
}

// Track if waiting for response
let waitingForResponse = false;

async function stopRecording(fullStop = false) {
    console.log('[DEBUG LIVE] stopRecording called, fullStop:', fullStop);

    // Stop the visual timer
    stopTimer();

    // Send audio to server
    socket.emit('stop_live_session', { session_id: currentSessionId });

    // Mark that we're waiting for response
    waitingForResponse = true;
    isProcessing = true;

    // Show processing state
    document.getElementById('typingIndicator').classList.add('active');
    document.getElementById('interruptBtn').style.display = 'block';
    document.getElementById('statusInfo').textContent = 'Processing audio...';

    if (fullStop) {
        // User clicked mic button - fully stop
        isRecording = false;
        liveSessionActive = false;

        if (audioWorklet) {
            audioWorklet.disconnect();
            audioWorklet = null;
        }

        if (audioContext) {
            await audioContext.close();
            audioContext = null;
        }

        if (audioStream) {
            audioStream.getTracks().forEach(track => track.stop());
            audioStream = null;
        }

        document.getElementById('micButton').classList.remove('recording');
        document.getElementById('recordingIndicator').classList.remove('active');
        document.getElementById('liveTranscriptionOverlay').classList.remove('active');

        console.log('[DEBUG LIVE] Fully stopped recording');
    } else {
        // Auto-stop (VAD) - keep mic active but pause until response completes
        liveSessionActive = false;

        // Reset for next utterance
        audioBuffer = [];
        sessionFullyReady = false;
        totalAudioBytes = 0;
        noiseFloor = 0.01;  // Reset adaptive noise floor
        hasDetectedVoice = false;

        // Keep mic button showing as recording
        document.getElementById('micButton').classList.add('recording');
        updateTranscriptionText('Waiting for response...');

        console.log('[DEBUG LIVE] Audio sent, waiting for response before resuming mic');
    }

    currentTranscription = '';
}

function arrayBufferToBase64(buffer) {
    let binary = '';
    const bytes = new Uint8Array(buffer);
    const len = bytes.byteLength;
    for (let i = 0; i < len; i++) {
        binary += String.fromCharCode(bytes[i]);
    }
    return window.btoa(binary);
}

// Agent Audio Playback
// Handles both WAV format (from model audio output) and raw PCM

// Helper to unlock audio context on user interaction
function initAgentAudio() {
    if (!agentAudioContext || agentAudioContext.state === 'closed') {
        agentAudioContext = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (agentAudioContext.state === 'suspended') {
        agentAudioContext.resume().then(() => {
            console.log('[DEBUG TTS] Agent audio context resumed on user interaction');
        });
    }
}

function handleAgentAudioChunk(data, isFirstChunk) {
    const raw = window.atob(data.audio);
    const buffer = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) {
        buffer[i] = raw.charCodeAt(i);
    }

    // Check if this is a WAV file (starts with "RIFF")
    const isWav = buffer.length > 4 &&
        buffer[0] === 0x52 && buffer[1] === 0x49 &&
        buffer[2] === 0x46 && buffer[3] === 0x46;

    if (isWav) {
        // Decode WAV using Web Audio API
        console.log('[DEBUG TTS] Received WAV audio chunk:', buffer.length, 'bytes');
        decodeAndPlayWav(buffer.buffer, isFirstChunk);
    } else {
        // Legacy: Raw PCM Int16
        console.log('[DEBUG TTS] Received raw PCM chunk:', buffer.length, 'bytes');
        const int16Array = new Int16Array(buffer.buffer);
        agentAudioQueue.push({type: 'pcm', data: int16Array});

        // FIX: Start playback if not already playing, even if isFirstChunk is missing
        if (!isPlayingAgentAudio) {
            console.log('[DEBUG TTS] Starting agent audio playback');
            // showSpeakingIndicator(true); // Assuming this function exists elsewhere or is intended to be added
            playAgentAudioQueue();
        }
    }
}

async function decodeAndPlayWav(arrayBuffer, isFirstChunk) {
    if (!agentAudioContext || agentAudioContext.state === 'closed') {
        agentAudioContext = new (window.AudioContext || window.webkitAudioContext)();
        nextPlayTime = agentAudioContext.currentTime;
    }

    // Resume context if suspended (browser autoplay policy)
    if (agentAudioContext.state === 'suspended') {
        await agentAudioContext.resume();
    }

    try {
        const audioBuffer = await agentAudioContext.decodeAudioData(arrayBuffer);
        console.log('[DEBUG TTS] Decoded WAV:', audioBuffer.duration.toFixed(2), 's,', audioBuffer.sampleRate, 'Hz');

        agentAudioQueue.push({type: 'decoded', buffer: audioBuffer});

        if (!isPlayingAgentAudio) {
            playAgentAudioQueue();
        }
    } catch (error) {
        console.error('[DEBUG TTS] Failed to decode WAV:', error);
    }
}

function playAgentAudioQueue() {
    if (agentAudioQueue.length === 0) {
        isPlayingAgentAudio = false;
        return;
    }
    isPlayingAgentAudio = true;

    const chunk = agentAudioQueue.shift();

    if (!agentAudioContext || agentAudioContext.state === 'closed') {
        agentAudioContext = new (window.AudioContext || window.webkitAudioContext)({
            sampleRate: 24000
        });
        nextPlayTime = agentAudioContext.currentTime;
    }

    let audioBufferToPlay;

    if (chunk.type === 'decoded') {
        // Already decoded WAV
        audioBufferToPlay = chunk.buffer;
    } else {
        // Raw PCM Int16
        const pcmChunk = chunk.data;
        const float32Array = new Float32Array(pcmChunk.length);
        for (let i = 0; i < pcmChunk.length; i++) {
            float32Array[i] = pcmChunk[i] / 32768;
        }
        audioBufferToPlay = agentAudioContext.createBuffer(1, float32Array.length, 24000);
        audioBufferToPlay.copyToChannel(float32Array, 0);
    }

    const source = agentAudioContext.createBufferSource();
    source.buffer = audioBufferToPlay;
    source.connect(agentAudioContext.destination);

    // Ensure nextPlayTime is not in the past
    if (nextPlayTime < agentAudioContext.currentTime) {
        nextPlayTime = agentAudioContext.currentTime;
    }

    source.start(nextPlayTime);
    nextPlayTime += audioBufferToPlay.duration;
    source.onended = playAgentAudioQueue;
}
