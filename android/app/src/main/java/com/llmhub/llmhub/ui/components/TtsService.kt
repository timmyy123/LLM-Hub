package com.llmhub.llmhub.ui.components

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.llmhub.llmhub.data.ThemePreferences
import com.llmhub.llmhub.data.LiteRtTtsModel
import com.llmhub.llmhub.data.PocketTtsModel
import com.llmhub.llmhub.data.SupertonicModel
import com.llmhub.llmhub.R
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.cancel
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.localFileName
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancelChildren
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.isActive
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.coroutines.coroutineContext
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Collections
import java.util.Locale
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.LinkedBlockingQueue

/**
 * Text-to-Speech service for reading AI responses aloud.
 * Supports streaming TTS with sentence buffering for smooth playback.
 * Integrates system default TTS with custom ONNX-based Kokoro models.
 */
/**
 * @param voiceCall Plays speech as call audio. A live voice chat sets this (with the device in
 * communication mode) so the device's echo canceller removes the reply from the microphone.
 */
class TtsService(
    private val context: Context,
    private val isTranslationFeature: Boolean = false,
    voiceCall: Boolean = false,
) {
    private var playbackAttributes: AudioAttributes = attributesFor(voiceCall)

    /** Takes effect from the next sentence. */
    var voiceCall: Boolean = voiceCall
        set(value) {
            if (field == value) return
            field = value
            playbackAttributes = attributesFor(value)
            if (isInitialized) tts?.setAudioAttributes(playbackAttributes)
        }

    private fun attributesFor(voiceCall: Boolean): AudioAttributes = AudioAttributes.Builder()
        .setUsage(if (voiceCall) AudioAttributes.USAGE_VOICE_COMMUNICATION else AudioAttributes.USAGE_MEDIA)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
        .build()


    private var tts: TextToSpeech? = null
    private var ortEnvironment: OrtEnvironment? = null
    @Volatile private var ortSession: OrtSession? = null
    // Held while the Kokoro session runs or closes: closing it mid-run aborts inside OrtSession.run.
    private val ortSessionLock = Any()
    private var pocketEngine: PocketTtsEngine? = null
    private var supertonicEngine: SupertonicEngine? = null
    @Volatile private var liteRtEngine: LiteRtTtsEngine? = null
    private var liteRtModel: String? = null
    private var speechLocale = Locale.getDefault()
    private val configurationScope = CoroutineScope(Dispatchers.Main + kotlinx.coroutines.SupervisorJob())
    private val _error = MutableStateFlow<String?>(null)
    val error: StateFlow<String?> = _error.asStateFlow()


    private var isInitialized = false
    private var isCustomTts = false
    private var currentModelDir: File? = null

    private val _isSpeaking = MutableStateFlow(false)
    val isSpeaking: StateFlow<Boolean> = _isSpeaking.asStateFlow()

    private val _currentText = MutableStateFlow("")
    val currentText: StateFlow<String> = _currentText.asStateFlow()

// Buffer for streaming text
    private val textBuffer = StringBuilder()
    private var utteranceId = 0
    // Track whether we're currently inside a think block during streaming
    private var insideThinkBlock = false
    private val thinkBlockBuffer = StringBuilder()
    // Track number of in-flight utterances so we can reliably set speaking=false for System TTS
    private val inFlightUtterances = AtomicInteger(0)

    // Track number of active custom TTS synthesis/playback tasks
    private val activeJobsCount = AtomicInteger(0)

    private val themePreferences = ThemePreferences(context)
    private var currentSpeechRate = 1.0f

    // Calls buffered before initialization completed
    private val pendingSpeakQueue = mutableListOf<String>()

    // AudioTrack-based playback: synthesis writes ShortArrays to this queue,
    // a dedicated playback coroutine drains it — zero file I/O, no MediaPlayer prepare latency.
    // Sentinel null signals end-of-stream so playback coroutine can exit cleanly.
    private val pcmQueue = LinkedBlockingQueue<ShortArray?>()
    @Volatile private var audioTrack: AudioTrack? = null
    private var playbackJob: Job? = null
    private var playbackEndTimeMs = 0L
    private var delayJob: Job? = null
    private var totalSamplesWritten = 0L

    // Single-worker synthesis queue: sentences are processed strictly in order.
    // UNLIMITED capacity so senders never block; one coroutine drains serially.
    private val sentenceChannel = Channel<String>(Channel.UNLIMITED)
    private var synthesisWorkerJob: Job? = null

    // Cached voice styles keyed by absolute file path — avoids re-reading .bin on every speakAppend
    private val voiceStyleCache = HashMap<String, FloatArray>()

    private val synthesisScope = CoroutineScope(Dispatchers.IO + Job())

    private val TOKEN_MAP = mapOf(
        '$' to 0, ';' to 1, ':' to 2, ',' to 3, '.' to 4, '!' to 5, '?' to 6,
        '¡' to 7, '¿' to 8, '—' to 9, '…' to 10, '"' to 11, '«' to 12, '»' to 13,
        '“' to 14, '”' to 15, ' ' to 16,
        'A' to 17, 'B' to 18, 'C' to 19, 'D' to 20, 'E' to 21, 'F' to 22, 'G' to 23,
        'H' to 24, 'I' to 25, 'J' to 26, 'K' to 27, 'L' to 28, 'M' to 29, 'N' to 30,
        'O' to 31, 'P' to 32, 'Q' to 33, 'R' to 34, 'S' to 35, 'T' to 36, 'U' to 37,
        'V' to 38, 'W' to 39, 'X' to 40, 'Y' to 41, 'Z' to 42,
        'a' to 43, 'b' to 44, 'c' to 45, 'd' to 46, 'e' to 47, 'f' to 48, 'g' to 49,
        'h' to 50, 'i' to 51, 'j' to 52, 'k' to 53, 'l' to 54, 'm' to 55, 'n' to 56,
        'o' to 57, 'p' to 58, 'q' to 59, 'r' to 60, 's' to 61, 't' to 62, 'u' to 63,
        'v' to 64, 'w' to 65, 'x' to 66, 'y' to 67, 'z' to 68,
        'ɑ' to 69, 'ɐ' to 70, 'ɒ' to 71, 'æ' to 72, 'ɓ' to 73, 'ʙ' to 74, 'β' to 75,
        'ɔ' to 76, 'ɕ' to 77, 'ç' to 78, 'ɗ' to 79, 'ɖ' to 80, 'ð' to 81, 'ʤ' to 82,
        'ə' to 83, 'ɘ' to 84, 'ɚ' to 85, 'ɛ' to 86, 'ɜ' to 87, 'ɝ' to 88, 'ɞ' to 89,
        'ɟ' to 90, 'ʄ' to 91, 'ɡ' to 92, 'ɠ' to 93, 'ɢ' to 94, 'ʛ' to 95, 'ɦ' to 96,
        'ɧ' to 97, 'ħ' to 98, 'ɥ' to 99, 'ʜ' to 100, 'ɨ' to 101, 'ɪ' to 102, 'ʝ' to 103,
        'ɭ' to 104, 'ɬ' to 105, 'ɫ' to 106, 'ɮ' to 107, 'ʟ' to 108, 'ɱ' to 109, 'ɯ' to 110,
        'ɰ' to 111, 'ŋ' to 112, 'ɳ' to 113, 'ɲ' to 114, 'ɴ' to 115, 'ø' to 116, 'ɵ' to 117,
        'ɸ' to 118, 'θ' to 119, 'œ' to 120, 'ɶ' to 121, 'ʘ' to 122, 'ɹ' to 123, 'ɺ' to 124,
        'ɾ' to 125, 'ɻ' to 126, 'ʀ' to 127, 'ʁ' to 128, 'ɽ' to 129, 'ʂ' to 130, 'ʃ' to 131,
        'ʈ' to 132, 'ʧ' to 133, 'ʉ' to 134, 'ʊ' to 135, 'ʋ' to 136, 'ⱱ' to 137, 'ʌ' to 138,
        'ɣ' to 139, 'ɤ' to 140, 'ʍ' to 141, 'χ' to 142, 'ʎ' to 143, 'ʏ' to 144, 'ʑ' to 145,
        'ʐ' to 146, 'ʒ' to 147, 'ʔ' to 148, 'ʡ' to 149, 'ʕ' to 150, 'ʢ' to 151, 'ǀ' to 152,
        'ǁ' to 153, 'ǂ' to 154, 'ǃ' to 155, 'ˈ' to 156, 'ˌ' to 157, 'ː' to 158, 'ˑ' to 159,
        'ʼ' to 160, 'ʴ' to 161, 'ʰ' to 162, 'ʱ' to 163, 'ʲ' to 164, 'ʷ' to 165, 'ˠ' to 166,
        'ˤ' to 167, '˞' to 168, '↓' to 169, '↑' to 170, '→' to 171, '↗' to 172, '↘' to 173,
        '̩' to 175, '\'' to 176, 'ᵻ' to 177
    )

    companion object {
        private const val TAG = "TtsService"

        // Sentence delimiters for buffering
        private val SENTENCE_DELIMITERS = setOf('.', '!', '?', '。', '！', '？')
    }

    init {
        clearTempTtsFiles()
        configurationScope.launch {
            error.collectLatest { message ->
                if (message != null) android.widget.Toast.makeText(context, message, android.widget.Toast.LENGTH_LONG).show()
            }
        }
        configurationScope.launch {
            if (isTranslationFeature) {
                initializeTts(null, "cpu")
            } else {
                combine(themePreferences.selectedTtsModel, themePreferences.selectedTtsDevice,
                    themePreferences.selectedTtsVoice) { model, device, voice ->
                    if (SupertonicModel.isModel(model) || model == PocketTtsModel.NAME) listOf(model, "cpu", "")
                    // Voices are packaged in the bundle and read per sentence: no reload on a voice change.
                    else if (LiteRtTtsModel.isModel(model)) listOf(model, if (LiteRtTtsModel.supportsGpu(model)) device else "cpu", "")
                    // ONNX Kokoro always runs on the CPU, so the device setting doesn't reload it.
                    else listOf(model, "cpu", voice)
                }.distinctUntilChanged().collectLatest { settings ->
                    isInitialized = false
                    isCustomTts = false
                    _error.value = null
                    stopAudioTrack()
                    activeJobsCount.set(0)
                    _isSpeaking.value = false
                    tts?.shutdown()
                    tts = null
                    withContext(Dispatchers.IO) {
                        pocketEngine?.close()
                        pocketEngine = null
                        supertonicEngine?.close()
                        supertonicEngine = null
                        liteRtEngine?.close()
                        liteRtEngine = null
                        synchronized(ortSessionLock) {
                            ortSession?.close()
                            ortSession = null
                        }
                    }
                    initializeTts(settings[0], settings[1] ?: "cpu")
                }
            }
        }
    }

    private suspend fun initializeTts(selectedModel: String?, selectedDevice: String) {
        Log.d(TAG, "initializeTts: selectedModel = $selectedModel, selectedDevice = $selectedDevice")
        if (selectedModel == PocketTtsModel.NAME) {
            try {
                check(PocketTtsModel.isComplete(context))
                withContext(Dispatchers.IO) {
                    pocketEngine = PocketTtsEngine(PocketTtsModel.directory(context), PocketTtsModel.voicesDirectory(context))
                }
                currentModelDir = PocketTtsModel.directory(context)
                isCustomTts = true
                isInitialized = true
                startAudioTrackPlayback()
                startSynthesisWorker()
                flushPendingQueue()
            } catch (e: kotlinx.coroutines.CancellationException) { throw e
            } catch (e: Exception) {
                Log.e(TAG, "Pocket TTS initialization failed", e)
                _error.value = context.getString(R.string.pocket_model_required)
                isInitialized = true
            }
            return
        }
        if (selectedModel != null && LiteRtTtsModel.isModel(selectedModel)) {
            try {
                check(LiteRtTtsModel.isComplete(context, selectedModel))
                val voice = LiteRtTtsModel.resolveVoice(selectedModel, liteRtVoice(selectedModel))
                liteRtEngine = LiteRtTtsEngine.create(
                    context, LiteRtTtsModel.file(context, selectedModel),
                    preferGpu = LiteRtTtsModel.supportsGpu(selectedModel) && selectedDevice.lowercase() == "gpu",
                    warmUpVoice = voice,
                    warmUpLocale = LiteRtTtsModel.synthesisLocale(selectedModel, voice),
                    speakingRate = currentSpeechRate
                )
                liteRtModel = selectedModel
                currentModelDir = LiteRtTtsModel.file(context, selectedModel).parentFile
                isCustomTts = true
                isInitialized = true
                startAudioTrackPlayback()
                startSynthesisWorker()
                flushPendingQueue()
            } catch (e: kotlinx.coroutines.CancellationException) { throw e
            } catch (e: Exception) {
                Log.e(TAG, "LiteRT-LM TTS initialization failed", e)
                _error.value = context.getString(R.string.litert_tts_model_unavailable)
                isInitialized = true
            }
            return
        }
        if (SupertonicModel.isModel(selectedModel)) {
            try {
                check(SupertonicModel.isComplete(context, selectedModel))
                // Assign inside the IO block so cancellation cannot orphan native sessions.
                withContext(Dispatchers.IO) {
                    supertonicEngine = SupertonicEngine(SupertonicModel.directory(context, selectedModel),
                        fp16 = selectedModel == SupertonicModel.FP16_NAME)
                }
                isCustomTts = true
                isInitialized = true
                currentModelDir = SupertonicModel.directory(context, selectedModel)
                startAudioTrackPlayback()
                startSynthesisWorker()
                flushPendingQueue()
            } catch (e: kotlinx.coroutines.CancellationException) { throw e
            } catch (e: Exception) {
                Log.e(TAG, "Supertonic initialization failed", e)
                _error.value = context.getString(R.string.supertonic_model_unavailable)
                // Keep the chosen engine explicit: user can finish its download or choose System TTS.
                isInitialized = true
            }
            return
        }
        if (selectedModel != null) {
            val model = ModelData.models.find { it.name == selectedModel }
            val modelDirName = model?.name?.replace(" ", "_")?.replace(Regex("[^a-zA-Z0-9_.-]"), "")
            val localName = model?.localFileName()
            val modelDir = if (modelDirName != null) File(File(context.filesDir, "models"), modelDirName) else null
            val modelFile = if (modelDir != null && localName != null) File(modelDir, localName) else null

            Log.d(TAG, "initializeTts: modelFile = ${modelFile?.absolutePath}, exists = ${modelFile?.exists()}, length = ${modelFile?.length()}")
            if (modelFile != null && modelFile.exists() && modelFile.length() > 0) {
                try {
                    try {
                        System.loadLibrary("onnxruntime")
                    } catch (t: Throwable) {
                        Log.w(TAG, "ONNX Runtime library load failed: ${t.message}. Might already be loaded.")
                    }

                    withContext(Dispatchers.IO) {
                        val env = OrtEnvironment.getEnvironment()
                        val cpuCount = Runtime.getRuntime().availableProcessors()
                        // ONNX Kokoro runs on the CPU: NNAPI rejects the model (AddNnapiSplit on a 256-wide split) on
                        // ONNX Runtime 1.24 and 1.32, so a GPU option only ever fell back to the CPU.
                        val opts = OrtSession.SessionOptions().apply {
                            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                            setIntraOpNumThreads(cpuCount)
                            setInterOpNumThreads(cpuCount)
                        }

                        ortEnvironment = env
                        val session = env.createSession(modelFile.absolutePath, opts)
                        Log.i(TAG, "ONNX TTS session created on the CPU")
                        ortSession = session
                        Log.d(TAG, "Model inputs: ${session.inputNames.toList()}")
                        Log.d(TAG, "Model outputs: ${session.outputNames.toList()}")
                        for (name in session.inputNames) {
                            val info = session.inputInfo[name]
                            Log.d(TAG, "  input '$name': ${info?.info}")
                        }
                        for (name in session.outputNames) {
                            val info = session.outputInfo[name]
                            Log.d(TAG, "  output '$name': ${info?.info}")
                        }
                    }

                    isCustomTts = true
                    isInitialized = true
                    currentModelDir = modelDir
                    initializeSystemTts()
                    startAudioTrackPlayback()
                    startSynthesisWorker()
                    flushPendingQueue()
                } catch (e: Exception) {
                    Log.e(TAG, "Error building custom ONNX TTS wrapper: ${e.message}", e)
                    initializeSystemTts()
                }
            } else {
                Log.w(TAG, "Custom TTS model file not found or empty, falling back to system default")
                initializeSystemTts()
            }
        } else {
            Log.d(TAG, "selectedModel is null, initializing system default TTS")
            initializeSystemTts()
        }
    }

    private fun initializeSystemTts() {
        tts = TextToSpeech(context) { status ->
            if (status == TextToSpeech.SUCCESS) {
                // Other features keep the engine's default audio; only a live voice chat plays as a call.
                if (voiceCall) tts?.setAudioAttributes(playbackAttributes)
                isInitialized = true
                flushPendingQueue()
                val locale = Locale.getDefault()
                val result = tts?.setLanguage(locale)

                if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                    Log.w(TAG, "Language not supported: $locale, falling back to English")
                    tts?.setLanguage(Locale.ENGLISH)
                }

                tts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                    override fun onStart(utteranceId: String?) {
                        inFlightUtterances.incrementAndGet()
                        _isSpeaking.value = true
                    }

                    override fun onDone(utteranceId: String?) {
                        val remaining = inFlightUtterances.decrementAndGet().coerceAtLeast(0)
                        if (remaining == 0) {
                            _isSpeaking.value = false
                        }
                    }

                    override fun onError(utteranceId: String?) {
                        Log.e(TAG, "TTS error for utterance: $utteranceId")
                        val remaining = inFlightUtterances.decrementAndGet().coerceAtLeast(0)
                        if (remaining == 0) {
                            _isSpeaking.value = false
                        }
                    }
                })

                Log.d(TAG, "System TTS initialized successfully")
            } else {
                Log.e(TAG, "System TTS initialization failed")
            }
        }
    }

    fun speak(text: String) {
        Log.d(TAG, "speak() called with text: '$text'")
        if (!isInitialized) {
            synchronized(pendingSpeakQueue) { pendingSpeakQueue.add(text) }
            return
        }

        if (!isTranslationFeature && !isCustomTts && tts == null && _error.value != null) {
            android.widget.Toast.makeText(context, _error.value, android.widget.Toast.LENGTH_LONG).show()
            return
        }
        if (text.isBlank()) {
            Log.w(TAG, "Cannot speak empty text")
            return
        }

        stop()
        textBuffer.clear()
        _currentText.value = text

        if (isCustomTts) {
            val cleanText = cleanTextForTts(text)
            val sentences = splitIntoSentences(cleanText)
            Log.d(TAG, "speak() custom TTS: split into ${sentences.size} sentences")

            activeJobsCount.addAndGet(sentences.size)
            _isSpeaking.value = activeJobsCount.get() > 0
            enqueueSentences(sentences)
        } else {
            val cleanText = cleanTextForTts(text)
            updateSystemTtsLanguage(cleanText)
            val chunks = splitIntoChunks(cleanText)
            Log.d(TAG, "speak() system TTS: split into ${chunks.size} chunks")

            _isSpeaking.value = true
            chunks.forEachIndexed { index, chunk ->
                val id = "utterance_${utteranceId++}"
                val queueMode = if (index == 0) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
                tts?.speak(chunk, queueMode, null, id)
            }
        }
    }

    fun speakAppend(text: String) {
        Log.d(TAG, "speakAppend() called with text: '$text'")
        if (!isInitialized) {
            Log.w(TAG, "TTS not initialized, buffering for later")
            synchronized(pendingSpeakQueue) { pendingSpeakQueue.add(text) }
            return
        }

        if (text.isBlank()) {
            Log.w(TAG, "Cannot speak empty text")
            return
        }

        _currentText.value = text

        if (isCustomTts) {
            val cleanText = cleanTextForTts(text)
            val sentences = splitIntoSentences(cleanText)
            Log.d(TAG, "speakAppend() custom TTS: split into ${sentences.size} sentences")

            activeJobsCount.addAndGet(sentences.size)
            _isSpeaking.value = activeJobsCount.get() > 0
            enqueueSentences(sentences)
        } else {
            val cleanText = cleanTextForTts(text)
            updateSystemTtsLanguage(cleanText)
            val chunks = splitIntoChunks(cleanText)
            Log.d(TAG, "speakAppend() system TTS: split into ${chunks.size} chunks")

            _isSpeaking.value = true
            chunks.forEach { chunk ->
                val id = "utterance_${utteranceId++}"
                tts?.speak(chunk, TextToSpeech.QUEUE_ADD, null, id)
            }
        }
    }

    private suspend fun liteRtVoice(model: String?): String =
        if (LiteRtTtsModel.isPocket(model)) themePreferences.pocketLiteRtVoice.first()
        else if (LiteRtTtsModel.isPhonon(model)) themePreferences.phononLiteRtVoice.first()
        else themePreferences.selectedTtsVoice.first()

    private fun startAudioTrackPlayback() {
        val sampleRate = supertonicEngine?.sampleRate ?: 24000
        val minBuf = AudioTrack.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT)
        // AudioTrack's default start threshold is its buffer capacity. A four-second
        // buffer therefore never starts for short Kokoro output (for example, a
        // single word producing 0.8 seconds of PCM). Keep a small streaming buffer;
        // the playback worker continuously feeds longer output after preloading it.
        val bufSize = maxOf(minBuf, sampleRate * 2 / 5) // at least 200 ms of mono PCM16
        val track = AudioTrack.Builder()
            .setAudioAttributes(playbackAttributes)
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(sampleRate)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(bufSize)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
        audioTrack = track
        totalSamplesWritten = 0L

        playbackJob = synthesisScope.launch(Dispatchers.IO) {
            while (isActive) {
                // poll with timeout so coroutine cancellation is checked every 50ms
                // (take() blocks forever and ignores cancellation, causing first-sentence skip)
                val pcm = pcmQueue.poll(50, java.util.concurrent.TimeUnit.MILLISECONDS)
                    ?: continue
                if (!isActive) break // re-check after unblocking
                recordEnvelope(pcm, totalSamplesWritten, sampleRate)
                val bb = ByteBuffer.allocate(pcm.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                for (s in pcm) bb.putShort(s)
                val bytes = bb.array()
                var offset = 0

                // AudioTrack was previously started when it was created, while Kokoro still
                // needed a second or more to synthesize its first buffer. That guaranteed an
                // underrun before any PCM arrived and some devices never advanced the playback
                // head afterwards. Preload the first buffer, then start playback.
                if (track.playState != AudioTrack.PLAYSTATE_PLAYING) {
                    val preloaded = track.write(
                        bytes,
                        0,
                        bytes.size,
                        AudioTrack.WRITE_NON_BLOCKING
                    )
                    if (preloaded > 0) {
                        offset = preloaded
                        totalSamplesWritten += preloaded / 2L
                    } else {
                        Log.e(TAG, "Unable to preload Kokoro PCM: AudioTrack.write returned $preloaded")
                    }

                    if (offset > 0 && isActive) {
                        track.play()
                    }
                }

                while (offset < bytes.size && isActive) {
                    val written = track.write(bytes, offset, bytes.size - offset)
                    if (written <= 0) break
                    offset += written
                    totalSamplesWritten += written / 2L
                }

                if (offset < bytes.size) {
                    Log.e(TAG, "Incomplete Kokoro PCM write: wrote $offset of ${bytes.size} bytes")
                }

                val rem = activeJobsCount.decrementAndGet().coerceAtLeast(0)
                if (rem == 0) {
                    delayJob?.cancel()
                    delayJob = launch {
                        val trackInstance = audioTrack
                        if (trackInstance != null) {
                            val targetSamples = totalSamplesWritten
                            val initialPlayed = try {
                                trackInstance.playbackHeadPosition.toLong() and 0xffffffffL
                            } catch (_: Exception) {
                                targetSamples
                            }
                            val samplesRemaining = (targetSamples - initialPlayed).coerceAtLeast(0L)
                            // Playback-head reporting can stall after an audio-route change or a
                            // device-side AudioTrack failure. Never leave the UI in Reading forever.
                            val deadlineMs = android.os.SystemClock.elapsedRealtime() +
                                (samplesRemaining * 1000L / sampleRate) + 2_000L
                            while (isActive && trackInstance.playState == AudioTrack.PLAYSTATE_PLAYING) {
                                val played = try {
                                    trackInstance.playbackHeadPosition.toLong() and 0xffffffffL
                                } catch (_: Exception) {
                                    targetSamples
                                }
                                if (played >= targetSamples) {
                                    break
                                }
                                if (android.os.SystemClock.elapsedRealtime() >= deadlineMs) {
                                    Log.w(TAG, "Timed out waiting for Kokoro playback completion: played=$played, target=$targetSamples")
                                    break
                                }
                                kotlinx.coroutines.delay(20)
                            }
                        }
                        if (activeJobsCount.get() == 0) {
                            _isSpeaking.value = false
                        }
                    }
                }
            }
        }
    }

    // Enqueue sentences for the serial synthesis worker. All callers funnel
    // sentences through sentenceChannel; the single worker processes them in
    // strict FIFO order so audio is never out-of-sequence.
    private fun enqueueSentences(sentences: List<String>) {
        for (sentence in sentences) {
            sentenceChannel.trySend(sentence)
        }
    }

    private fun startSynthesisWorker() {
        synthesisWorkerJob?.cancel()
        synthesisWorkerJob = synthesisScope.launch {
            val pocket = pocketEngine
            if (pocket != null) {
                for (sentence in sentenceChannel) {
                    var unqueuedChunks = 1
                    try {
                        val voice = PocketTtsModel.voiceFile(context, themePreferences.pocketVoice.first())
                            ?: error("No Pocket voice selected")
                        val chunks = SupertonicEngine.chunks(sentence, 240)
                        activeJobsCount.addAndGet(chunks.size - 1)
                        unqueuedChunks = chunks.size
                        for (chunk in chunks) {
                            val worker = coroutineContext
                            val audio = pocket.synthesize(chunk, voice) { !worker.isActive }
                            if (!worker.isActive) throw kotlinx.coroutines.CancellationException()
                            check(audio.isNotEmpty())
                            pcmQueue.put(ShortArray(audio.size) { (audio[it].coerceIn(-1f, 1f) * 32767f).toInt().toShort() })
                            unqueuedChunks--
                        }
                    } catch (e: kotlinx.coroutines.CancellationException) { throw e
                    } catch (e: Exception) {
                        Log.e(TAG, "Pocket TTS synthesis failed", e)
                        _error.value = context.getString(R.string.pocket_speech_failed)
                        if (activeJobsCount.addAndGet(-unqueuedChunks).coerceAtLeast(0) == 0) _isSpeaking.value = false
                    }
                }
                return@launch
            }
            val liteRt = liteRtEngine
            if (liteRt != null) {
                val model = liteRtModel
                // PocketTTS and Phonon stream any length; Kokoro pays a full static-shape pass per clause.
                val clauseLength = if (LiteRtTtsModel.isPocket(model) || LiteRtTtsModel.isPhonon(model)) 240 else LiteRtTtsEngine.KOKORO_CLAUSE_CHARS
                for (sentence in sentenceChannel) {
                    // Playback retires one job per queued chunk and waits for the audio to finish before
                    // reporting silence, so the sentence's job is handed to its first chunk, not dropped here.
                    var jobPending = true
                    try {
                        val voice = LiteRtTtsModel.resolveVoice(model, liteRtVoice(model))
                        val locale = LiteRtTtsModel.synthesisLocale(model, voice)
                        for (clause in SupertonicEngine.chunks(LiteRtTtsEngine.sanitize(sentence), clauseLength)) {
                            var samples = 0
                            var peak = 0f
                            liteRt.synthesize(clause, voice, locale) { audio ->
                                samples += audio.size
                                for (value in audio) if (kotlin.math.abs(value) > peak) peak = kotlin.math.abs(value)
                                if (jobPending) jobPending = false else activeJobsCount.incrementAndGet()
                                pcmQueue.put(ShortArray(audio.size) { (audio[it].coerceIn(-1f, 1f) * 32767f).toInt().toShort() })
                            }
                            Log.d(TAG, "LiteRT-LM voice $voice: ${clause.length} chars -> $samples samples, peak $peak")
                        }
                    } catch (e: kotlinx.coroutines.CancellationException) { throw e
                    } catch (e: Exception) {
                        // An utterance aborted by stop() fails like any other; it is not an error to show.
                        if (!isActive) throw kotlinx.coroutines.CancellationException()
                        Log.e(TAG, "LiteRT-LM TTS synthesis failed", e)
                        _error.value = context.getString(R.string.litert_tts_speech_failed)
                    }
                    if (jobPending && activeJobsCount.decrementAndGet().coerceAtLeast(0) == 0) _isSpeaking.value = false
                }
                return@launch
            }
            val supertonic = supertonicEngine
            if (supertonic != null) {
                for (sentence in sentenceChannel) {
                    var unqueuedChunks = 1
                    try {
                        val key = themePreferences.supertonicVoice.first()
                        val voiceFile = SupertonicModel.voiceFile(context, key)
                        if (voiceFile == null) {
                            _error.value = context.getString(R.string.tts_please_download_voice)
                            val rem = activeJobsCount.decrementAndGet().coerceAtLeast(0)
                            if (rem == 0) _isSpeaking.value = false
                            continue
                        }
                        val style = SupertonicModel.parseVoice(voiceFile.readText())
                        val chosenLanguage = themePreferences.supertonicLanguage.first()
                        val language = chosenLanguage.ifEmpty { speechLocale.language.let { if (it == "in") "id" else it } }
                        require(language in SupertonicModel.languages)
                        val chunks = SupertonicEngine.chunks(sentence, if (language in listOf("ko", "ja")) 120 else 300)
                        activeJobsCount.addAndGet(chunks.size - 1)
                        unqueuedChunks = chunks.size
                        for (chunk in chunks) {
                            val worker = coroutineContext
                            val audio = supertonic.synthesize(chunk, language, style, currentSpeechRate) { !worker.isActive }
                            if (!worker.isActive) throw kotlinx.coroutines.CancellationException()
                            pcmQueue.put(ShortArray(audio.size) { (audio[it].coerceIn(-1f, 1f) * 32767f).toInt().toShort() })
                            unqueuedChunks--
                        }
                    } catch (e: kotlinx.coroutines.CancellationException) { throw e
                    } catch (e: Exception) {
                        Log.e(TAG, "Supertonic synthesis failed", e)
                        _error.value = context.getString(R.string.supertonic_speech_failed)
                        // Playback owns queued chunks; remove only work that failed before enqueueing.
                        val remaining = activeJobsCount.addAndGet(-unqueuedChunks).coerceAtLeast(0)
                        if (remaining == 0) _isSpeaking.value = false
                    }
                }
                return@launch
            }
            val voice = themePreferences.selectedTtsVoice.first()
            val modelDir = currentModelDir ?: return@launch

            val voiceFile = resolveVoiceFile(modelDir, voice) ?: run {
                Log.e(TAG, "No voice style file found in synthesis worker")
                return@launch
            }

            val voiceStyles: FloatArray = voiceStyleCache.getOrPut(voiceFile.absolutePath) {
                val bytes = voiceFile.readBytes()
                val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                FloatArray(buf.remaining()).also { buf.get(it) }
            }
            val maxStyleRows = voiceStyles.size / 256

            loadCmuDictIfNeeded()

            for (sentence in sentenceChannel) {
                if (!isActive) {
                    val rem = activeJobsCount.decrementAndGet().coerceAtLeast(0)
                    if (rem == 0) _isSpeaking.value = false
                    continue
                }
                if (sentence.isBlank()) {
                    val rem = activeJobsCount.decrementAndGet().coerceAtLeast(0)
                    if (rem == 0) _isSpeaking.value = false
                    continue
                }

                val isChineseOrJapanese = voice.startsWith("zf") || voice.startsWith("zm") ||
                        voice.startsWith("jf") || voice.startsWith("jm") ||
                        sentence.any { it in '\u4E00'..'\u9FFF' || it in '\u3040'..'\u30FF' }

                if (isChineseOrJapanese && tts != null) {
                    Log.i(TAG, "Routing Chinese/Japanese sentence to System TTS for native speech")
                    updateSystemTtsLanguage(sentence, voice)
                    tts?.speak(sentence, TextToSpeech.QUEUE_ADD, null, "utterance_${utteranceId++}")
                    val rem = activeJobsCount.decrementAndGet().coerceAtLeast(0)
                    if (rem == 0) _isSpeaking.value = false
                    continue
                }

                val phonemes = textToPhonemes(sentence, voice)
                val tokens = mutableListOf<Int>()
                tokens.add(0)
                for (ch in phonemes) {
                    TOKEN_MAP[ch]?.let { tokens.add(it) }
                }
                tokens.add(0)

                Log.d(TAG, "sentence='$sentence' phonemes='$phonemes' tokens=${tokens.size}")

                if (tokens.size <= 2) {
                    Log.w(TAG, "No tokens produced for '$sentence', falling back to system TTS")
                    updateSystemTtsLanguage(sentence, voice)
                    tts?.speak(sentence, TextToSpeech.QUEUE_ADD, null, "utterance_${utteranceId++}")
                    val rem = activeJobsCount.decrementAndGet().coerceAtLeast(0)
                    if (rem == 0) _isSpeaking.value = false
                    continue
                }

                val seqLen = tokens.size.coerceIn(0, maxStyleRows - 1)
                val styleVector = FloatArray(256).also {
                    System.arraycopy(voiceStyles, seqLen * 256, it, 0, 256)
                }

                synthesizeAndQueue(tokens, styleVector)
            }
        }
    }

    private suspend fun synthesizeAndQueue(tokens: List<Int>, styleVector: FloatArray) {
        try {
            if (!coroutineContext.isActive) {
                val rem = activeJobsCount.decrementAndGet().coerceAtLeast(0)
                if (rem == 0) _isSpeaking.value = false
                return
            }
            val env = ortEnvironment ?: run {
                val rem = activeJobsCount.decrementAndGet().coerceAtLeast(0)
                if (rem == 0) _isSpeaking.value = false
                return
            }
            val session = ortSession ?: run {
                val rem = activeJobsCount.decrementAndGet().coerceAtLeast(0)
                if (rem == 0) _isSpeaking.value = false
                return
            }

            val inputIdsBuf = LongBuffer.wrap(tokens.map { it.toLong() }.toLongArray())
            val inputIdsTensor = OnnxTensor.createTensor(env, inputIdsBuf, longArrayOf(1, tokens.size.toLong()))
            val styleBuf = FloatBuffer.wrap(styleVector)
            val styleTensor = OnnxTensor.createTensor(env, styleBuf, longArrayOf(1, 256))
            val speedBuf = FloatBuffer.wrap(floatArrayOf(currentSpeechRate))
            val speedTensor = OnnxTensor.createTensor(env, speedBuf, longArrayOf(1))

            val audioData = try {
                synchronized(ortSessionLock) {
                    // Settings change or shutdown may have closed the session since it was read above.
                    if (ortSession !== session) return@synchronized null
                    session.run(mapOf("input_ids" to inputIdsTensor, "style" to styleTensor, "speed" to speedTensor)).use { result ->
                        val iterator = result.iterator()
                        if (!iterator.hasNext()) return@use null
                        val outputTensor = iterator.next().value as OnnxTensor
                        when (val tensorType = outputTensor.info.type) {
                            ai.onnxruntime.OnnxJavaType.FLOAT -> {
                                val fb = outputTensor.floatBuffer
                                FloatArray(fb.remaining()).also { fb.get(it) }
                            }
                            ai.onnxruntime.OnnxJavaType.FLOAT16 -> {
                                val bb = outputTensor.byteBuffer.order(ByteOrder.LITTLE_ENDIAN)
                                val count = bb.remaining() / 2
                                FloatArray(count) { fp16ToFloat(bb.getShort()) }
                            }
                            else -> { Log.e(TAG, "Unsupported output type: $tensorType"); null }
                        }
                    }
                }
            } finally {
                inputIdsTensor.close(); styleTensor.close(); speedTensor.close()
            }

            if (audioData != null && audioData.isNotEmpty() && coroutineContext.isActive) {
                val peak = audioData.maxOfOrNull { kotlin.math.abs(it) } ?: 0f
                val scale = if (peak > 0.001f) 0.9f / peak else 1.0f
                val pcmData = ShortArray(audioData.size) { i ->
                    ((audioData[i] * scale).coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                }
                Log.d(TAG, "Generated ${audioData.size} samples (${audioData.size / 24000.0}s)")
                pcmQueue.put(pcmData)
                _isSpeaking.value = true
            } else {
                Log.e(TAG, "Audio synthesis failed or was cancelled")
                val rem = activeJobsCount.decrementAndGet().coerceAtLeast(0)
                if (rem == 0) _isSpeaking.value = false
            }
        } catch (ce: kotlinx.coroutines.CancellationException) {
            val rem = activeJobsCount.decrementAndGet().coerceAtLeast(0)
            if (rem == 0) _isSpeaking.value = false
            throw ce
        } catch (e: Exception) {
            Log.e(TAG, "Error in synthesizeAndQueue: ${e.message}", e)
            val rem = activeJobsCount.decrementAndGet().coerceAtLeast(0)
            if (rem == 0) _isSpeaking.value = false
        }
    }

    // Loudness of the PCM queued to the AudioTrack, in 20 ms blocks starting at sample envelopeStart,
    // so the UI can follow the reply's voice as it is heard (VibeVoice's orb).
    private val envelopeLock = Any()
    private val envelope = ArrayDeque<Float>()
    private var envelopeStart = 0L
    private var envelopeBlock = 480

    private fun recordEnvelope(pcm: ShortArray, firstSample: Long, sampleRate: Int) {
        val block = (sampleRate / 50).coerceAtLeast(1)
        synchronized(envelopeLock) {
            if (envelope.isEmpty() || envelopeBlock != block) {
                envelope.clear()
                envelopeBlock = block
                envelopeStart = firstSample
            }
            var i = 0
            while (i < pcm.size) {
                val end = minOf(i + block, pcm.size)
                var sum = 0.0
                for (j in i until end) { val v = pcm[j] / 32768.0; sum += v * v }
                envelope.addLast((kotlin.math.sqrt(sum / (end - i)) * 3.2).toFloat().coerceIn(0f, 1f))
                i = end
            }
        }
    }

    /**
     * Loudness (0..1) of the reply at the current playback position. -1 when it can't be known (the
     * system TTS engine plays the audio itself).
     */
    fun outputLevel(): Float {
        if (!isCustomTts) return if (_isSpeaking.value) -1f else 0f
        val track = audioTrack ?: return 0f
        val head = try { track.playbackHeadPosition.toLong() and 0xffffffffL } catch (_: Exception) { return 0f }
        synchronized(envelopeLock) {
            val index = ((head - envelopeStart) / envelopeBlock).toInt()
            if (index < 0) return 0f
            // Drop the blocks already played.
            val drop = minOf(index, envelope.size)
            repeat(drop) { envelope.removeFirst() }
            envelopeStart += drop.toLong() * envelopeBlock
            return envelope.firstOrNull() ?: 0f
        }
    }

    private fun stopAudioTrack() {
        synchronized(envelopeLock) { envelope.clear() }
        synthesisWorkerJob?.cancel()
        synthesisWorkerJob = null
        delayJob?.cancel()
        delayJob = null
        playbackEndTimeMs = 0L
        totalSamplesWritten = 0L
        // Drain pending sentences so the channel is empty for next use
        while (!sentenceChannel.isEmpty) sentenceChannel.tryReceive()
        playbackJob?.cancel()
        playbackJob = null
        pcmQueue.clear()
        try { audioTrack?.pause() } catch (_: Exception) {}
        try { audioTrack?.flush() } catch (_: Exception) {}
        try { audioTrack?.stop() } catch (_: Exception) {}
        try { audioTrack?.release() } catch (_: Exception) {}
        audioTrack = null
    }

    fun addStreamingText(partialText: String) {
        val filtered = filterThinkBlocks(partialText)
        if (filtered.isEmpty()) return

        textBuffer.append(filtered)

        val bufferedText = textBuffer.toString()
        val lastChar = bufferedText.lastOrNull()

        if (lastChar != null && lastChar in SENTENCE_DELIMITERS) {
            val sentences = extractCompleteSentences(bufferedText)

            sentences.forEach { sentence ->
                if (sentence.isNotBlank()) {
                    speakAppend(sentence)
                }
            }

            val remaining = bufferedText.substringAfterLast(lastChar, "")
            textBuffer.clear()
            textBuffer.append(remaining)
        }
    }

    private fun filterThinkBlocks(text: String): String {
        thinkBlockBuffer.append(text)
        val combined = thinkBlockBuffer.toString()
        thinkBlockBuffer.clear()

        val openTags = listOf("​​THINK​​", "<think>")
        val closeTags = listOf("​​ENDTHINK​​", "</think>")

        val result = StringBuilder()
        var pos = 0
        while (pos < combined.length) {
            if (!insideThinkBlock) {
                var nearestOpen = -1
                var nearestOpenLen = 0
                var nearestCloseLen = 0
                for (i in openTags.indices) {
                    val idx = combined.indexOf(openTags[i], pos, ignoreCase = true)
                    if (idx != -1 && (nearestOpen == -1 || idx < nearestOpen)) {
                        nearestOpen = idx
                        nearestOpenLen = openTags[i].length
                        nearestCloseLen = closeTags[i].length
                    }
                }
                if (nearestOpen == -1) {
                    result.append(combined.substring(pos))
                    break
                }
                result.append(combined.substring(pos, nearestOpen))
                insideThinkBlock = true
                pos = nearestOpen + nearestOpenLen
            } else {
                var nearestClose = -1
                var nearestCloseLen = 0
                for (closeTag in closeTags) {
                    val idx = combined.indexOf(closeTag, pos, ignoreCase = true)
                    if (idx != -1 && (nearestClose == -1 || idx < nearestClose)) {
                        nearestClose = idx
                        nearestCloseLen = closeTag.length
                    }
                }
                if (nearestClose == -1) {
                    thinkBlockBuffer.append(combined.substring(pos))
                    break
                }
                insideThinkBlock = false
                pos = nearestClose + nearestCloseLen
            }
        }
        return result.toString()
    }

    private fun flushPendingQueue() {
        val pending = synchronized(pendingSpeakQueue) {
            val copy = pendingSpeakQueue.toList()
            pendingSpeakQueue.clear()
            copy
        }
        if (pending.isNotEmpty()) {
            Log.d(TAG, "Flushing ${pending.size} buffered speakAppend calls")
            pending.forEach { speakAppend(it) }
        }
    }

    fun flushStreamingBuffer() {
        val remaining = textBuffer.toString().trim()
        Log.d(TAG, "flushStreamingBuffer: remaining = '$remaining'")
        if (remaining.isNotBlank()) {
            speakAppend(remaining)
        }
        textBuffer.clear()
    }

    fun stop() {
        synchronized(pendingSpeakQueue) { pendingSpeakQueue.clear() }
        try { tts?.stop() } catch (_: Exception) {}
        if (isCustomTts) {
            synthesisScope.coroutineContext[Job]?.cancelChildren()
            // The native synthesis loop only stops when told to; cancelling the worker is not enough.
            liteRtEngine?.cancel()
            stopAudioTrack()
            // Restart fresh AudioTrack + serial synthesis worker for next utterance
            startAudioTrackPlayback()
            startSynthesisWorker()
            activeJobsCount.set(0)
            insideThinkBlock = false
            thinkBlockBuffer.clear()
            // Text still waiting for its sentence end belongs to the stopped reply too.
            textBuffer.clear()
            _isSpeaking.value = false
            _currentText.value = ""
        } else {
            textBuffer.clear()
            inFlightUtterances.set(0)
            _isSpeaking.value = false
            _currentText.value = ""
        }
    }

    fun pause() {
        try { tts?.stop() } catch (_: Exception) {}
        if (isCustomTts) {
            try { audioTrack?.pause() } catch (_: Exception) {}
            _isSpeaking.value = false
        } else {
            _isSpeaking.value = false
        }
    }

    fun isSpeaking(): Boolean {
        return _isSpeaking.value || tts?.isSpeaking == true
    }

    fun setSpeechRate(rate: Float) {
        currentSpeechRate = rate.coerceIn(0.5f, 2.0f)
        tts?.setSpeechRate(currentSpeechRate)
    }

    fun setPitch(pitch: Float) {
        tts?.setPitch(pitch.coerceIn(0.5f, 2.0f))
    }

    fun setLanguage(locale: Locale) {
        speechLocale = locale
        tts?.setLanguage(locale)
    }

    private fun cleanTextForTts(text: String): String {
        return text
            .replace(Regex("​​THINK​​[\\s\\S]*?​​ENDTHINK​​"), "")
            .replace(Regex("<think>[\\s\\S]*?</think>", RegexOption.IGNORE_CASE), "")
            .replace("​", "")
            .replace(Regex("\\*\\*(.+?)\\*\\*"), "$1")
            .replace(Regex("_(.+?)_"), "$1")
            .replace(Regex("\\*(.+?)\\*"), "$1")
            .replace(Regex("^#+\\s+"), "")
            .replace(Regex("```[\\s\\S]*?```"), "")
            .replace(Regex("`(.+?)`"), "$1")
            .replace(Regex("\\[([^\\]]+)\\]\\([^)]+\\)"), "$1")
            .replace(Regex("^[•\\-*]\\s+", RegexOption.MULTILINE), "")
            // Expand common abbreviations so they don't break sentence splitting
            .replace(Regex("\\be\\.g\\."), "for example")
            .replace(Regex("\\bi\\.e\\."), "that is")
            .replace(Regex("\\betc\\."), "et cetera")
            .replace(Regex("\\bvs\\."), "versus")
            .replace(Regex("\\bDr\\."), "Doctor")
            .replace(Regex("\\bMr\\."), "Mister")
            .replace(Regex("\\bMrs\\."), "Missus")
            .replace(Regex("\\bMs\\."), "Miss")
            .replace(Regex("\\s+"), " ")
            .trim()
    }

    private fun extractCompleteSentences(text: String): List<String> {
        val sentences = mutableListOf<String>()
        var currentSentence = StringBuilder()

        for (char in text) {
            currentSentence.append(char)
            if (char in SENTENCE_DELIMITERS) {
                sentences.add(currentSentence.toString())
                currentSentence = StringBuilder()
            }
        }

        return sentences
    }

    private fun splitIntoChunks(text: String, maxLength: Int = 4000): List<String> {
        if (text.length <= maxLength) {
            return listOf(text)
        }

        val chunks = mutableListOf<String>()
        var currentChunk = StringBuilder()
        val sentences = text.split(Regex("(?<=[.!?])\\s+"))

        for (sentence in sentences) {
            if (currentChunk.length + sentence.length > maxLength) {
                if (currentChunk.isNotEmpty()) {
                    chunks.add(currentChunk.toString())
                    currentChunk = StringBuilder()
                }

                if (sentence.length > maxLength) {
                    val words = sentence.split(" ")
                    for (word in words) {
                        if (currentChunk.length + word.length + 1 > maxLength) {
                            chunks.add(currentChunk.toString())
                            currentChunk = StringBuilder()
                        }
                        if (currentChunk.isNotEmpty()) currentChunk.append(" ")
                        currentChunk.append(word)
                    }
                } else {
                    currentChunk.append(sentence)
                }
            } else {
                if (currentChunk.isNotEmpty()) currentChunk.append(" ")
                currentChunk.append(sentence)
            }
        }

        if (currentChunk.isNotEmpty()) {
            chunks.add(currentChunk.toString())
        }

        return chunks
    }

    private fun splitIntoSentences(text: String): List<String> {
        if (text.isBlank()) return emptyList()
        val maxChunkLength = 200

        // Strip markdown list markers and join bullet items into prose so they
        // don't produce orphaned tiny fragments like "topics)?"
        val normalized = text
            .replace(Regex("^\\s*[-*•]\\s+", RegexOption.MULTILINE), "")
            .replace(Regex("^\\s*\\d+\\.\\s+", RegexOption.MULTILINE), "")
            .replace(Regex("\\n{2,}"), ". ")
            .replace('\n', ' ')
            .replace(Regex("\\s+"), " ")
            .trim()

        val rawChunks = normalized.split(Regex("(?<=[.!?。！？])\\s+"))
        val merged = mutableListOf<String>()
        for (chunk in rawChunks) {
            val trimmed = chunk.trim()
            if (trimmed.isEmpty()) continue
            // Merge orphaned short fragments (closing parens, single words) into previous
            if (trimmed.length < 30 && merged.isNotEmpty()) {
                merged[merged.lastIndex] = merged.last() + " " + trimmed
            } else {
                merged.add(trimmed)
            }
        }

        val result = mutableListOf<String>()
        for (chunk in merged) {
            if (chunk.length > maxChunkLength) {
                var start = 0
                while (start < chunk.length) {
                    val end = (start + maxChunkLength).coerceAtMost(chunk.length)
                    val breakAt = if (end < chunk.length) {
                        val spaceIdx = chunk.lastIndexOf(' ', end)
                        if (spaceIdx > start) spaceIdx else end
                    } else end
                    val sub = chunk.substring(start, breakAt).trim()
                    if (sub.isNotEmpty()) result.add(sub)
                    start = breakAt
                }
            } else {
                result.add(chunk)
            }
        }
        return result
    }

    private fun resolveVoiceFile(modelDir: File, requestedVoice: String): File? {
        // Collect all Kokoro model dirs to search — voice .bin files are shared across variants
        val modelsRoot = modelDir.parentFile ?: modelDir
        val searchDirs = modelsRoot.listFiles()
            ?.filter { it.isDirectory && it.name.startsWith("Kokoro") }
            ?.sortedByDescending { it.name == modelDir.name } // prefer current model dir first
            ?: listOf(modelDir)

        for (dir in searchDirs) {
            val requested = File(dir, "$requestedVoice.bin")
            if (requested.exists() && requested.length() > 0) return requested
        }

        val preferredFallbacks = listOf("af_sky", "af")
        for (voice in preferredFallbacks) {
            for (dir in searchDirs) {
                val file = File(dir, "$voice.bin")
                if (file.exists() && file.length() > 0) {
                    Log.w(TAG, "Requested voice $requestedVoice missing; falling back to ${file.absolutePath}")
                    return file
                }
            }
        }

        val firstInstalled = searchDirs.flatMap { dir ->
            dir.listFiles()?.filter { it.isFile && it.name.endsWith(".bin") && it.length() > 0 } ?: emptyList()
        }.minByOrNull { it.name }
        if (firstInstalled != null) {
            Log.w(TAG, "Requested voice $requestedVoice missing; falling back to ${firstInstalled.absolutePath}")
        }
        return firstInstalled
    }

    private fun clearTempTtsFiles() {
        try {
            val files = context.cacheDir.listFiles { _, name -> name.startsWith("tts_chunk_") || name.startsWith("tts_stream_") }
            files?.forEach { file ->
                try { file.delete() } catch (_: Exception) {}
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error cleaning temp files: ${e.message}")
        }
    }

    // CMU dict: WORD -> IPA string, loaded lazily from cmudict_ipa.dict in any Kokoro model dir
    // Overrides for words the CMU dict gets wrong — typically abbreviations that
    // share spelling with common pronouns/articles (IT=I.T., A=letter A, I=letter I)
    private val DICT_OVERRIDES = mapOf(
        "IT"  to "ɪt",
        "ITS" to "ɪts",
        "IS"  to "ɪz",
        "IN"  to "ɪn",
        "IF"  to "ɪf",
        "A"   to "ə",
        "AN"  to "æn",
        "AS"  to "æz",
        "AT"  to "æt",
        "BE"  to "biː",
        "BY"  to "baɪ",
        "DO"  to "duː",
        "GO"  to "ɡoʊ",
        "HE"  to "hiː",
        "ME"  to "miː",
        "MY"  to "maɪ",
        "NO"  to "noʊ",
        "OF"  to "əv",
        "ON"  to "ɒn",
        "OR"  to "ɔːɹ",
        "SO"  to "soʊ",
        "TO"  to "tuː",
        "UP"  to "ʌp",
        "US"  to "ʌs",
        "WE"  to "wiː"
    )

    private var cmuDict: Map<String, String>? = null

    private fun loadCmuDictIfNeeded() {
        if (cmuDict != null) return
        val modelsRoot = currentModelDir?.parentFile ?: return
        val dictFile = modelsRoot.listFiles()
            ?.filter { it.isDirectory && it.name.startsWith("Kokoro") }
            ?.flatMap { dir -> listOf(File(dir, "cmudict_ipa.dict")) }
            ?.firstOrNull { it.exists() && it.length() > 0 }
            ?: return
        try {
            val map = HashMap<String, String>(130000)
            dictFile.bufferedReader().forEachLine { line ->
                if (line.startsWith(";;;") || line.isBlank()) return@forEachLine
                val tab = line.indexOf('\t')
                if (tab > 0) {
                    val word = line.substring(0, tab).trim().uppercase()
                    val ipa = line.substring(tab + 1).split(",").first().trim()
                    map[word] = ipa
                }
            }
            cmuDict = map
            Log.d(TAG, "Loaded CMU dict: ${map.size} entries from ${dictFile.absolutePath}")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load CMU dict: ${e.message}")
        }
    }

    private fun getLocaleForText(text: String, voice: String? = null): Locale {
        val isDevanagari = text.any { it in '\u0900'..'\u097F' }
        val isJapanese = text.any { it in '\u3040'..'\u30FF' || it in '\u31F0'..'\u31FF' || it in '\uFF66'..'\uFF9F' }
        val isChinese = (text.any { it in '\u4E00'..'\u9FFF' } && !isJapanese) || voice?.startsWith("zf") == true || voice?.startsWith("zm") == true
        val isKorean = text.any { it in '\uAC00'..'\uD7A3' || it in '\u1100'..'\u11FF' }

        return when {
            isJapanese || voice?.startsWith("jf") == true || voice?.startsWith("jm") == true -> Locale.JAPAN
            isDevanagari || voice?.startsWith("hf") == true || voice?.startsWith("hm") == true -> Locale("hi", "IN")
            isChinese -> Locale.SIMPLIFIED_CHINESE
            isKorean -> Locale.KOREA
            voice?.startsWith("ef") == true || voice?.startsWith("em") == true -> Locale("es", "ES")
            voice?.startsWith("ff") == true || voice?.startsWith("fm") == true -> Locale.FRANCE
            voice?.startsWith("if") == true || voice?.startsWith("im") == true -> Locale.ITALY
            voice?.startsWith("pf") == true || voice?.startsWith("pm") == true -> Locale("pt", "PT")
            voice?.startsWith("gf") == true || voice?.startsWith("gm") == true -> Locale.GERMANY
            else -> Locale.getDefault()
        }
    }

    private fun updateSystemTtsLanguage(text: String, voiceParam: String? = null) {
        try {
            val voice = voiceParam ?: runCatching { runBlocking { themePreferences.selectedTtsVoice.first() } }.getOrNull()
            val locale = getLocaleForText(text, voice)
            val res = tts?.setLanguage(locale)
            Log.d(TAG, "updateSystemTtsLanguage: setLanguage to $locale, result=$res")
        } catch (e: Exception) {
            Log.w(TAG, "updateSystemTtsLanguage failed: ${e.message}")
        }
    }

    private fun textToPhonemes(text: String, voice: String): String {
        val hasDevanagari = text.any { it in '\u0900'..'\u097F' }
        val hasJapanese = text.any { it in '\u3040'..'\u30FF' || it in '\u31F0'..'\u31FF' || it in '\uFF66'..'\uFF9F' }
        val hasChinese = (text.any { it in '\u4E00'..'\u9FFF' } && !hasJapanese) || voice.startsWith("zf") || voice.startsWith("zm")
        val voiceLang = when {
            hasJapanese || voice.startsWith("jf") || voice.startsWith("jm") -> "ja"
            hasDevanagari || voice.startsWith("hf") || voice.startsWith("hm") -> "hi"
            hasChinese -> "zh"
            voice.startsWith("ef") || voice.startsWith("em") -> "es"
            voice.startsWith("ff") || voice.startsWith("fm") -> "fr"
            voice.startsWith("if") || voice.startsWith("im") -> "it"
            voice.startsWith("pf") || voice.startsWith("pm") -> "pt"
            voice.startsWith("gf") || voice.startsWith("gm") -> "de"
            else -> "en"
        }

        Log.d(TAG, "textToPhonemes: detected voiceLang='$voiceLang' for voice='$voice' (hasJapanese=$hasJapanese, hasDevanagari=$hasDevanagari)")

        return when (voiceLang) {
            "ja" -> japaneseToPhonemes(text)
            "hi" -> devanagariToPhonemes(text)
            "zh" -> chineseToPhonemes(text)
            "es" -> spanishToPhonemes(text)
            "fr" -> frenchToPhonemes(text)
            "it" -> italianToPhonemes(text)
            "pt" -> portugueseToPhonemes(text)
            else -> englishToPhonemes(text)
        }
    }

    private fun japaneseToPhonemes(text: String): String {
        val validChars = TOKEN_MAP.keys.toSet()
        val result = StringBuilder()

        val kanaMap = mapOf(
            "あ" to "a", "い" to "i", "う" to "u", "え" to "e", "お" to "o",
            "ア" to "a", "イ" to "i", "ウ" to "u", "エ" to "e", "オ" to "o",
            "か" to "ka", "き" to "ki", "く" to "ku", "け" to "ke", "こ" to "ko",
            "カ" to "ka", "キ" to "ki", "ク" to "ku", "ケ" to "ke", "コ" to "ko",
            "が" to "ga", "ぎ" to "gi", "ぐ" to "gu", "げ" to "ge", "ご" to "go",
            "ガ" to "ga", "ギ" to "gi", "グ" to "gu", "ゲ" to "ge", "ゴ" to "go",
            "さ" to "sa", "し" to "ʃi", "す" to "su", "せ" to "se", "そ" to "so",
            "サ" to "sa", "シ" to "ʃi", "ス" to "su", "セ" to "se", "ソ" to "so",
            "ざ" to "za", "じ" to "ʤi", "ず" to "zu", "ぜ" to "ze", "ぞ" to "zo",
            "ザ" to "za", "ジ" to "ʤi", "ズ" to "zu", "ゼ" to "ze", "ゾ" to "zo",
            "た" to "ta", "ち" to "ʧi", "つ" to "tsu", "て" to "te", "と" to "to",
            "タ" to "ta", "チ" to "ʧi", "ツ" to "tsu", "テ" to "te", "ト" to "to",
            "だ" to "da", "ぢ" to "ʤi", "づ" to "zu", "で" to "de", "ど" to "do",
            "ダ" to "da", "ヂ" to "ʤi", "ヅ" to "zu", "デ" to "de", "ド" to "do",
            "な" to "na", "に" to "ni", "ぬ" to "nu", "ね" to "ne", "の" to "no",
            "ナ" to "na", "ニ" to "ni", "ヌ" to "nu", "ネ" to "ne", "ノ" to "no",
            "は" to "ha", "ひ" to "hi", "ふ" to "fu", "へ" to "he", "ほ" to "ho",
            "ハ" to "ha", "ヒ" to "hi", "フ" to "fu", "ヘ" to "he", "ホ" to "ho",
            "ば" to "ba", "び" to "bi", "ぶ" to "bu", "べ" to "be", "ぼ" to "bo",
            "バ" to "ba", "ビ" to "bi", "ブ" to "bu", "ベ" to "be", "ボ" to "bo",
            "ぱ" to "pa", "ぴ" to "pi", "ぷ" to "pu", "ぺ" to "pe", "ぽ" to "po",
            "パ" to "pa", "ピ" to "pi", "プ" to "pu", "ペ" to "pe", "ポ" to "po",
            "ま" to "ma", "み" to "mi", "む" to "mu", "め" to "me", "も" to "mo",
            "マ" to "ma", "ミ" to "mi", "ム" to "mu", "メ" to "me", "モ" to "mo",
            "や" to "ja", "ゆ" to "ju", "よ" to "jo",
            "ヤ" to "ja", "ユ" to "ju", "ヨ" to "jo",
            "ら" to "ra", "り" to "ri", "る" to "ru", "れ" to "re", "ろ" to "ro",
            "ラ" to "ra", "リ" to "ri", "ル" to "ru", "レ" to "re", "ロ" to "ro",
            "わ" to "wa", "を" to "o", "ん" to "n",
            "ワ" to "wa", "ヲ" to "o", "ン" to "n",
            "きゃ" to "kja", "きゅ" to "kju", "きょ" to "kjo",
            "キャ" to "kja", "キュ" to "kju", "キョ" to "kjo", "しゃ" to "ʃa", "しゅ" to "ʃu", "しょ" to "ʃo",
            "シャ" to "ʃa", "シュ" to "ʃu", "ショ" to "ʃo", "ちゃ" to "ʧa", "ちゅ" to "ʧu", "ちょ" to "ʧo",
            "チャ" to "ʧa", "チュ" to "ʧu", "チョ" to "ʧo", "にゃ" to "nja", "にゅ" to "nju", "にょ" to "njo",
            "ニャ" to "nja", "ニュ" to "nju", "ニョ" to "njo", "ひゃ" to "hja", "ひゅ" to "hju", "ひょ" to "hjo",
            "ヒャ" to "hja", "ヒュ" to "hju", "ヒョ" to "hjo", "みゃ" to "mja", "みゅ" to "mju", "みょ" to "mjo",
            "ミャ" to "mja", "ミュ" to "mju", "ミョ" to "mjo", "りゃ" to "rja", "りゅ" to "rju", "りょ" to "rjo",
            "リャ" to "rja", "リュ" to "rju", "リョ" to "rjo", "ぎゃ" to "gja", "ぎゅ" to "gju", "ぎょ" to "gjo",
            "ギャ" to "gja", "ギュ" to "gju", "ギョ" to "gjo", "じゃ" to "ʤa", "じゅ" to "ʤu", "じょ" to "ʤo",
            "ジャ" to "ʤa", "ジュ" to "ʤu", "ジョ" to "ʤo", "びゃ" to "bja", "びゅ" to "bju", "びょ" to "bjo",
            "ビャ" to "bja", "ビュ" to "bju", "ビョ" to "bjo", "ぴゃ" to "pja", "ぴゅ" to "pju", "ぴょ" to "pjo",
            "ピャ" to "pja", "ピュ" to "pju", "ピョ" to "pjo",
            "ー" to "", "っ" to "", "ッ" to ""
        )

        var i = 0
        val chars = text
        while (i < chars.length) {
            val ch = chars[i]
            when {
                ch.isWhitespace() -> {
                    if (result.isNotEmpty() && result.last() != ' ') result.append(' ')
                    i++
                }
                ch in SENTENCE_DELIMITERS -> {
                    if (ch in validChars) result.append(ch)
                    i++
                }
                else -> {
                    var matched = false
                    if (i + 1 < chars.length) {
                        val pair = chars.substring(i, i + 2)
                        if (kanaMap.containsKey(pair)) {
                            val ipa = kanaMap[pair]!!
                            for (c in ipa) if (c in validChars) result.append(c)
                            i += 2
                            matched = true
                        }
                    }
                    if (!matched) {
                        val s = ch.toString()
                        if (kanaMap.containsKey(s)) {
                            val ipa = kanaMap[s]!!
                            for (c in ipa) if (c in validChars) result.append(c)
                        } else if (ch in validChars) {
                            result.append(ch)
                        }
                        i++
                    }
                }
            }
        }

        val resStr = result.toString().replace(Regex(" +"), " ").trim()
        Log.d(TAG, "japaneseToPhonemes: '$text' -> '$resStr'")
        return resStr
    }

    private fun chineseToPhonemes(text: String): String {
        val validChars = TOKEN_MAP.keys.toSet()
        val result = StringBuilder()

        val pinyinMap = mapOf(
            '没' to "mei", '问' to "wen", '题' to "ti", '主' to "zhu", '要' to "yao",
            '在' to "zai", '于' to "yu", '机' to "ji", '器' to "qi", '人' to "ren",
            '有' to "you", '更' to "geng", '新' to "xin", '其' to "qi", '内' to "nei",
            '部' to "bu", '状' to "zhuang", '态' to "tai", '因' to "yin", '此' to "ci",
            '即' to "ji", '便' to "bian", '获' to "huo", '取' to "qu", '了' to "le",
            '出' to "chu", '发' to "fa", '地' to "di", '目' to "mu", '的' to "de",
            '和' to "he", '乘' to "cheng", '客' to "ke", '信' to "xin", '息' to "xi",
            '它' to "ta", '也' to "ye", '能' to "neng", '将' to "jiang", '这' to "zhe",
            '些' to "xie", '锁' to "suo", '定' to "ding", '随' to "sui", '后' to "hou",
            '不' to "bu", '断' to "duan", '误' to "wu", '听' to "ting", '日' to "ri",
            '期' to "qi", '导' to "dao", '致' to "zhi", '相' to "xiang", '同' to "tong",
            '提' to "ti", '示' to "shi", '环' to "huan", '节' to "jie", '反' to "fan",
            '复' to "fu", '循' to "xun", '无' to "wu", '法' to "fa", '继' to "ji",
            '续' to "xu", '进' to "jin", '行' to "xing", '下' to "xia", '一' to "yi",
            '步' to "bu", '你' to "ni", '好' to "hao", '我' to "wo", '是' to "shi",
            '中' to "zhong", '国' to "guo", '文' to "wen", '字' to "zi", '转' to "zhuan",
            '语' to "yu", '音' to "yin", '大' to "da", '小' to "xiao", '多' to "duo",
            '少' to "shao", '高' to "gao", '兴' to "xing", '看' to "kan", '到' to "dao"
        )

        for (ch in text) {
            when {
                ch.isWhitespace() -> {
                    if (result.isNotEmpty() && result.last() != ' ') result.append(' ')
                }
                ch in SENTENCE_DELIMITERS -> {
                    if (ch in validChars) result.append(ch)
                }
                ch in pinyinMap.keys -> {
                    pinyinMap[ch]?.let { str -> for (c in str) if (c in validChars) result.append(c) }
                    result.append(' ')
                }
                ch in validChars -> {
                    result.append(ch)
                }
            }
        }
        val resStr = result.toString().replace(Regex(" +"), " ").trim()
        Log.d(TAG, "chineseToPhonemes: '$text' -> '$resStr'")
        return resStr
    }

    private fun devanagariToPhonemes(text: String): String {
        val validChars = TOKEN_MAP.keys.toSet()
        val result = StringBuilder()

        val vowels = mapOf(
            'अ' to "ə", 'आ' to "ɑː", 'इ' to "ɪ", 'ई' to "iː",
            'उ' to "ʊ", 'ऊ' to "uː", 'ऋ' to "rɪ", 'ए' to "eː",
            'ऐ' to "æ", 'ओ' to "oː", 'औ' to "ɔː"
        )

        val matras = mapOf(
            'ा' to "ɑː", 'ि' to "ɪ", 'ी' to "iː", 'ุ' to "ʊ", 'ู' to "uː",
            'ृ' to "rɪ", 'े' to "eː", 'ै' to "æ", 'ो' to "oː", 'ौ' to "ɔː",
            'ं' to "ŋ", 'ँ' to "m", 'ः' to "h"
        )

        val consonants = mapOf(
            'क' to "k", 'ख' to "k", 'ग' to "ɡ", 'घ' to "ɡ", 'ङ' to "ŋ",
            'च' to "ʧ", 'छ' to "ʧ", 'ज' to "ʤ", 'झ' to "ʤ", 'ञ' to "ɲ",
            'ट' to "ʈ", 'ठ' to "ʈ", 'ड' to "ɖ", 'ढ' to "ɖ", 'ण' to "ɳ",
            'त' to "t", 'थ' to "t", 'द' to "d", 'ध' to "d", 'न' to "n",
            'प' to "p", 'फ' to "f", 'ब' to "b", 'भ' to "b", 'म' to "m",
            'य' to "j", 'र' to "r", 'ल' to "l", 'व' to "v",
            'श' to "ʃ", 'ष' to "ʂ", 'स' to "s", 'ह' to "h",
            'ड़' to "ɽ", 'ढ़' to "ɽ", 'ਫ਼' to "f", 'ਜ਼' to "z", 'क़' to "k", 'ਖ਼' to "x", 'ग़' to "ɣ"
        )

        val charArray = text.toCharArray()
        var i = 0
        while (i < charArray.size) {
            val ch = charArray[i]
            when {
                ch.isWhitespace() -> {
                    if (result.isNotEmpty() && result.last() != ' ') result.append(' ')
                    i++
                }
                ch in SENTENCE_DELIMITERS -> {
                    if (ch in validChars) result.append(ch)
                    i++
                }
                ch in vowels.keys -> {
                    vowels[ch]?.let { str -> for (c in str) if (c in validChars) result.append(c) }
                    i++
                }
                ch in consonants.keys -> {
                    consonants[ch]?.let { str -> for (c in str) if (c in validChars) result.append(c) }

                    val nextCh = charArray.getOrNull(i + 1)
                    if (nextCh != null && nextCh in matras.keys) {
                        matras[nextCh]?.let { str -> for (c in str) if (c in validChars) result.append(c) }
                        i += 2
                    } else if (nextCh == '्') {
                        i += 2 // Halant suppresses inherent schwa
                    } else {
                        if (nextCh == null || nextCh.isWhitespace() || nextCh in SENTENCE_DELIMITERS) {
                            // Word boundary
                        } else {
                            if ('ə' in validChars) result.append('ə')
                        }
                        i++
                    }
                }
                ch in matras.keys -> {
                    matras[ch]?.let { str -> for (c in str) if (c in validChars) result.append(c) }
                    i++
                }
                ch.isLetter() -> {
                    val latinStr = ch.toString().lowercase()
                    try {
                        val ipa = com.github.medavox.ipa_transcribers.Language.ENGLISH.transcriber.transcribe(latinStr)
                        for (c in ipa) { if (c in validChars) result.append(c) }
                    } catch (_: Exception) {
                        if (ch in validChars) result.append(ch)
                    }
                    i++
                }
                else -> {
                    if (ch in validChars) result.append(ch)
                    i++
                }
            }
        }

        val resStr = result.toString().replace(Regex(" +"), " ").trim()
        Log.d(TAG, "devanagariToPhonemes: '$text' -> '$resStr'")
        return resStr
    }

    private fun spanishToPhonemes(text: String): String {
        val validChars = TOKEN_MAP.keys.toSet()
        val result = StringBuilder()

        val tokens = Regex("[\\p{L}\\p{M}']+|[.,!?;:\"\\s]").findAll(text)
        for (match in tokens) {
            val token = match.value
            when {
                token.isBlank() -> result.append(' ')
                token.matches(Regex("[.,!?;:\"]")) -> result.append(token)
                else -> {
                    val cleaned = token.lowercase()
                        .replace("á", "a").replace("é", "e").replace("í", "i").replace("ó", "o").replace("ú", "u").replace("ü", "u")
                        .replace("ñ", "ɲ").replace("ll", "j").replace("ch", "ʧ").replace("rr", "r").replace("z", "s").replace("v", "b")
                    for (ch in cleaned) {
                        if (ch in validChars) result.append(ch)
                    }
                }
            }
        }
        val resStr = result.toString().replace(Regex(" +"), " ").trim()
        Log.d(TAG, "spanishToPhonemes: '$text' -> '$resStr'")
        return resStr
    }

    private fun frenchToPhonemes(text: String): String {
        val validChars = TOKEN_MAP.keys.toSet()
        val result = StringBuilder()

        val tokens = Regex("[\\p{L}\\p{M}']+|[.,!?;:\"\\s]").findAll(text)
        for (match in tokens) {
            val token = match.value
            when {
                token.isBlank() -> result.append(' ')
                token.matches(Regex("[.,!?;:\"]")) -> result.append(token)
                else -> {
                    val cleaned = token.lowercase()
                        .replace("é", "e").replace("è", "e").replace("ê", "e").replace("ë", "e")
                        .replace("à", "a").replace("â", "a").replace("ç", "s").replace("ù", "u").replace("û", "u").replace("ô", "o")
                        .replace("eau", "o").replace("au", "o").replace("ai", "e").replace("ei", "e")
                        .replace("ou", "u").replace("ch", "ʃ")
                    for (ch in cleaned) {
                        if (ch in validChars) result.append(ch)
                    }
                }
            }
        }
        val resStr = result.toString().replace(Regex(" +"), " ").trim()
        Log.d(TAG, "frenchToPhonemes: '$text' -> '$resStr'")
        return resStr
    }

    private fun italianToPhonemes(text: String): String {
        val validChars = TOKEN_MAP.keys.toSet()
        val result = StringBuilder()

        val tokens = Regex("[\\p{L}\\p{M}']+|[.,!?;:\"\\s]").findAll(text)
        for (match in tokens) {
            val token = match.value
            when {
                token.isBlank() -> result.append(' ')
                token.matches(Regex("[.,!?;:\"]")) -> result.append(token)
                else -> {
                    val cleaned = token.lowercase()
                        .replace("à", "a").replace("è", "e").replace("é", "e").replace("ì", "i").replace("ò", "o").replace("ó", "o").replace("ù", "u")
                        .replace("gli", "ʎ").replace("gn", "ɲ").replace("sc", "ʃ").replace("ch", "k")
                    for (ch in cleaned) {
                        if (ch in validChars) result.append(ch)
                    }
                }
            }
        }
        return result.toString().replace(Regex(" +"), " ").trim()
    }

    private fun portugueseToPhonemes(text: String): String {
        val validChars = TOKEN_MAP.keys.toSet()
        val result = StringBuilder()

        val tokens = Regex("[\\p{L}\\p{M}']+|[.,!?;:\"\\s]").findAll(text)
        for (match in tokens) {
            val token = match.value
            when {
                token.isBlank() -> result.append(' ')
                token.matches(Regex("[.,!?;:\"]")) -> result.append(token)
                else -> {
                    for (ch in portugueseWordToPhonemes(token)) {
                        if (ch in validChars) result.append(ch)
                    }
                }
            }
        }
        val phonemes = result.toString().replace(Regex(" +"), " ").trim()
        Log.d(TAG, "portugueseToPhonemes: '$text' -> '$phonemes'")
        return phonemes
    }

    /**
     * Lightweight Brazilian Portuguese G2P for Kokoro's pf_/pm_ voices.
     *
     * Kokoro's Portuguese pack is trained for pt-BR phonemes. The former
     * letter-for-letter converter discarded distinctions such as é/ê, ó/ô,
     * nh/lh, soft g, and Brazilian final vowels, which made Portuguese sound
     * Spanish. This keeps the conversion on the custom Kokoro path while
     * preserving the phonetic distinctions its voice pack expects.
     */
    private fun portugueseWordToPhonemes(word: String): String {
        var value = word.lowercase(Locale.ROOT)
            // Common Brazilian nasal diphthongs must be processed before accents.
            .replace("ões", "ojʃ")
            .replace("ão", "ɐw")
            .replace("ãe", "ɐj")
            .replace("õe", "oj")
            .replace(Regex("am$"), "ɐw")
            .replace(Regex("em$"), "ej")
            // Keep Portuguese open/closed vowels instead of flattening them.
            .replace("á", "a").replace("à", "a")
            .replace("â", "ɐ").replace("ã", "ɐ")
            .replace("é", "ɛ").replace("ê", "e")
            .replace("í", "i")
            .replace("ó", "ɔ").replace("ô", "o").replace("õ", "o")
            .replace("ú", "u")
            .replace("ç", "s")
            .replace("ch", "ʃ")
            .replace("lh", "ʎ")
            .replace("nh", "ɲ")
            .replace("rr", "ʁ")
            .replace("qu", "k")
            .replace("gu", "g")

        val output = StringBuilder()
        fun isVowel(char: Char?): Boolean = char != null && char in "aeiouɛɔɐ"

        for (index in value.indices) {
            val char = value[index]
            val previous = value.getOrNull(index - 1)
            val next = value.getOrNull(index + 1)
            val phoneme = when (char) {
                'c' -> if (next == 'e' || next == 'i' || next == 'ɛ') "s" else "k"
                'g' -> if (next == 'e' || next == 'i' || next == 'ɛ') "ʒ" else "g"
                'j' -> "ʒ"
                'x' -> "ʃ"
                'r' -> if (index == 0 || previous == 'ʁ' || next == null) "ʁ" else "ɾ"
                's' -> if (isVowel(previous) && isVowel(next)) "z" else "s"
                'z' -> "z"
                'd' -> if (next == 'i') "dʒ" else "d"
                't' -> if (next == 'i') "tʃ" else "t"
                // Brazilian Portuguese commonly reduces word-final e/o to i/u.
                'e' -> if (next == null) "i" else "e"
                'o' -> if (next == null) "u" else "o"
                // In coda position, m/n nasalise the preceding vowel rather than
                // sounding as a separate Spanish-style consonant.
                'm', 'n' -> if (next == null || !isVowel(next)) "" else char.toString()
                'h' -> ""
                else -> char.toString()
            }
            output.append(phoneme)
        }
        return output.toString()
    }

    private fun englishToPhonemes(text: String): String {
        loadCmuDictIfNeeded()
        val dict = cmuDict

        val validChars = TOKEN_MAP.keys.toSet()
        val result = StringBuilder()

        // Split into word/punctuation tokens using Unicode letter matching
        val tokens = Regex("[\\p{L}\\p{M}']+|[.,!?;:\"\\s]").findAll(text)
        for (match in tokens) {
            val token = match.value
            when {
                token.isBlank() -> result.append(' ')
                token.matches(Regex("[.,!?;:\"]")) -> result.append(token)
                token.matches(Regex("[\\p{L}\\p{M}']+")) -> {
                    val upper = token.uppercase().trimEnd('\'')
                    // Check overrides first — CMU dict has wrong pronunciations for
                    // common function words that share spelling with abbreviations
                    val ipa = DICT_OVERRIDES[upper] ?: dict?.get(upper)
                    val dictValidChars = ipa?.filter { it in validChars } ?: ""

                    // All-caps acronym not in dict (or dict returned no valid tokens) → spell each letter
                    if (dictValidChars.isEmpty() && token.length in 2..6 && token.all { c -> c.isUpperCase() }) {
                        token.forEachIndexed { i, ch ->
                            val letterIpa = dict?.get(ch.toString())
                            if (letterIpa != null) {
                                for (char in letterIpa) { if (char in validChars) result.append(char) }
                            } else {
                                try {
                                    val lp = com.github.medavox.ipa_transcribers.Language.ENGLISH.transcriber.transcribe(ch.toString().lowercase())
                                    for (char in lp) { if (char in validChars) result.append(char) }
                                } catch (_: Exception) {}
                            }
                            if (i < token.length - 1) result.append(' ')
                        }
                    } else {
                        val phonemes = if (dictValidChars.isNotEmpty()) {
                            // Use dict IPA — already confirmed it has valid chars
                            ipa!!
                        } else {
                            // Dict missing or useless — pass lowercase to IPA transcriber
                            try {
                                com.github.medavox.ipa_transcribers.Language.ENGLISH.transcriber.transcribe(token.lowercase())
                            } catch (e: Exception) {
                                token.lowercase()
                            }
                        }
                        for (char in phonemes) {
                            if (char in validChars) result.append(char)
                        }
                    }
                }
            }
        }
        return result.toString().replace(Regex(" +"), " ").trim()
    }

    private fun fp16ToFloat(half: Short): Float {
        val h = half.toInt() and 0xFFFF
        val sign = (h ushr 15) shl 31
        val exp = (h ushr 10) and 0x1F
        val mant = h and 0x3FF
        val bits = when {
            exp == 0 && mant == 0 -> sign
            exp == 0x1F && mant != 0 -> sign or 0x7FC00000
            exp == 0x1F -> sign or 0x7F800000
            exp == 0 -> {
                var e = -14; var m = mant shl 1
                while (m and 0x400 == 0) { e--; m = m shl 1 }
                sign or ((e + 127) shl 23) or ((m and 0x3FF) shl 13)
            }
            else -> sign or ((exp + 112) shl 23) or (mant shl 13)
        }
        return java.lang.Float.intBitsToFloat(bits)
    }

    private fun writeWavFile(pcmData: ShortArray, sampleRate: Int, outFile: File) {
        val totalAudioLen = pcmData.size * 2
        val totalDataLen = totalAudioLen + 36
        val longSampleRate = sampleRate.toLong()
        val channels = 1
        val byteRate = sampleRate * channels * 2

        val header = ByteArray(44)
        header[0] = 'R'.code.toByte()
        header[1] = 'I'.code.toByte()
        header[2] = 'F'.code.toByte()
        header[3] = 'F'.code.toByte()
        header[4] = (totalDataLen and 0xff).toByte()
        header[5] = ((totalDataLen shr 8) and 0xff).toByte()
        header[6] = ((totalDataLen shr 16) and 0xff).toByte()
        header[7] = ((totalDataLen shr 24) and 0xff).toByte()
        header[8] = 'W'.code.toByte()
        header[9] = 'A'.code.toByte()
        header[10] = 'V'.code.toByte()
        header[11] = 'E'.code.toByte()
        header[12] = 'f'.code.toByte()
        header[13] = 'm'.code.toByte()
        header[14] = 't'.code.toByte()
        header[15] = ' '.code.toByte()
        header[16] = 16
        header[17] = 0
        header[18] = 0
        header[19] = 0
        header[20] = 1
        header[21] = 0
        header[22] = channels.toByte()
        header[23] = 0
        header[24] = (longSampleRate and 0xff).toByte()
        header[25] = ((longSampleRate shr 8) and 0xff).toByte()
        header[26] = ((longSampleRate shr 16) and 0xff).toByte()
        header[27] = ((longSampleRate shr 24) and 0xff).toByte()
        header[28] = (byteRate and 0xff).toByte()
        header[29] = ((byteRate shr 8) and 0xff).toByte()
        header[30] = ((byteRate shr 16) and 0xff).toByte()
        header[31] = ((byteRate shr 24) and 0xff).toByte()
        header[32] = 2
        header[33] = 0
        header[34] = 16
        header[35] = 0
        header[36] = 'd'.code.toByte()
        header[37] = 'a'.code.toByte()
        header[38] = 't'.code.toByte()
        header[39] = 'a'.code.toByte()
        header[40] = (totalAudioLen and 0xff).toByte()
        header[41] = ((totalAudioLen shr 8) and 0xff).toByte()
        header[42] = ((totalAudioLen shr 16) and 0xff).toByte()
        header[43] = ((totalAudioLen shr 24) and 0xff).toByte()

        outFile.outputStream().use { fos ->
            fos.write(header)
            val byteBuf = ByteBuffer.allocate(pcmData.size * 2).order(ByteOrder.LITTLE_ENDIAN)
            for (sample in pcmData) {
                byteBuf.putShort(sample)
            }
            fos.write(byteBuf.array())
        }
    }

    fun shutdown() {
        val configurationJob = configurationScope.coroutineContext[Job]
        configurationScope.cancel()
        synchronized(pendingSpeakQueue) { pendingSpeakQueue.clear() }
        liteRtEngine?.cancel()
        synthesisScope.coroutineContext[Job]?.cancel()
        stopAudioTrack()
        tts?.shutdown()
        tts = null
        CoroutineScope(Dispatchers.IO).launch {
            // Initialization can still be returning from a native session creation.
            configurationJob?.join()
            pocketEngine?.close()
            pocketEngine = null
            supertonicEngine?.close()
            supertonicEngine = null
            liteRtEngine?.close()
            liteRtEngine = null
            synchronized(ortSessionLock) {
                try { ortSession?.close() } catch (_: Exception) {}
                ortSession = null
            }
            ortEnvironment = null
        }
        // OrtEnvironment is process-wide; other ONNX services can still be using it.
        isInitialized = false
        cmuDict = null
        voiceStyleCache.clear()
        clearTempTtsFiles()
    }
}
