package com.llmhub.llmhub.components

import android.Manifest
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.MicOff
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.material3.RadioButton
import androidx.compose.ui.semantics.Role
import com.llmhub.llmhub.R
import com.llmhub.llmhub.ui.components.AudioInputService
import com.llmhub.llmhub.ui.components.ReplyVoice
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch

/**
 * The model side of a hands-free voice conversation (VibeVoice, Live Camera): the screen's [HandsFreeVoiceState]
 * records a turn when the user speaks and hands it over here.
 */
interface HandsFreeVoiceModel {
    val isModelLoaded: StateFlow<Boolean>
    val isRecording: StateFlow<Boolean>
    val isResponding: StateFlow<Boolean>
    val liveConversation: StateFlow<Boolean>
    /** Hold to talk: the microphone is open only while the user holds the orb; letting go sends the turn. */
    val holdToTalk: StateFlow<Boolean>
    /** Noise filter slider, 0..1 (0.5 = default): how far above background noise a voice must be to start a turn. */
    val noiseFilter: StateFlow<Float>
    /** Interrupt strength slider, 0..1 (0.5 = default): how loud and long the user must talk over a reply to stop it. */
    val interruptStrength: StateFlow<Float>
    fun setNoiseFilter(value: Float)
    fun setInterruptStrength(value: Float)
    fun setRecording(recording: Boolean)
    /** The turn's recording: a 16 kHz mono float32 WAV (AudioInputService.stopRecording), or null. */
    fun setAudioData(data: ByteArray?)
    /** Answers the turn set with [setAudioData]. */
    fun sendVoiceTurn()
    fun cancelResponse()
    fun clearCurrentAudioInput()
    /** Live transcription while the user speaks; false when the turn is transcribed after it ends. */
    fun startLive(): Boolean = false
    fun feedLive(pcm16Bytes: ByteArray) {}
    /** Sends the live transcript as the turn; false when none was running. */
    fun finishLiveTurn(): Boolean = false
    fun cancelLive() {}
    /** The longest turn: 29.5 s, or what an LFM3 speech model's context holds (lfm3AudioLimitMs). */
    val maxTurnMs: Long get() = 29_500L
}

/** The hands-free conversation on a voice screen: listening, turn taking, barge-in and pausing. */
@Stable
class HandsFreeVoiceState internal constructor(val audioService: AudioInputService) {
    /** The user started the conversation (tapped the orb). */
    var isChatActive by mutableStateOf(false)
    /** Listening is paused by the user (the reply, if any, keeps playing). */
    var isPaused by mutableStateOf(false)
    var hasAudioPermission by mutableStateOf(false)
    internal var isAutoStopping by mutableStateOf(false)
    /** Hold to talk: the user is holding the orb. */
    var isHolding by mutableStateOf(false)
        internal set
    internal var onHoldEnd: () -> Unit = {}
    internal var isManualStopping by mutableStateOf(false)
    internal var onInterrupt: () -> Unit = {}
    internal var onStart: () -> Unit = {}
    internal var stopListening: () -> Unit = {}

    fun orbState(isResponding: Boolean, isSpeaking: Boolean): VoiceOrbState = when {
        !isChatActive -> VoiceOrbState.Idle
        isSpeaking -> VoiceOrbState.Speaking
        isResponding -> VoiceOrbState.Thinking
        isPaused -> VoiceOrbState.Paused
        else -> VoiceOrbState.Listening
    }

    /** Stops the reply (voice and generation) so the user can talk; listening carries on. */
    fun interruptReply() = onInterrupt()

    fun start() {
        isPaused = false
        isChatActive = true
        onStart()
    }

    /** Ends the conversation: the microphone closes and the reply stops. */
    fun end() {
        isChatActive = false
        stopListening()
        onInterrupt()
    }

    /** Hold to talk, the orb pressed: the reply (if any) stops and the microphone opens. */
    fun holdStart() {
        isPaused = false
        if (!isChatActive) start() else interruptReply()
        isHolding = true
    }

    /** Hold to talk, the orb let go: the turn so far is sent. */
    fun holdEnd() {
        if (!isHolding) return
        isHolding = false
        onHoldEnd()
    }

    /** The orb: starts the conversation, interrupts the reply, or pauses and resumes listening. */
    fun onOrbTap(isResponding: Boolean, isSpeaking: Boolean) {
        when {
            !isChatActive -> start()
            isSpeaking || isResponding -> interruptReply()
            else -> isPaused = !isPaused
        }
    }
}

/**
 * Runs a hands-free conversation for [model], with [voice] speaking the replies: the microphone waits for the user's
 * voice and ends the turn on a pause; in a live conversation it keeps listening while the reply plays (call audio with
 * the echo canceller), so speaking over the reply interrupts it. Leaving the app pauses it.
 * [holdListening]: don't start listening now (a settings sheet is open, say).
 */
@Composable
fun rememberHandsFreeVoice(
    model: HandsFreeVoiceModel,
    voice: ReplyVoice,
    holdListening: Boolean = false,
): HandsFreeVoiceState {
    val context = LocalContext.current
    val audioService = remember { AudioInputService(context) }
    val state = remember { HandsFreeVoiceState(audioService) }
    val coroutineScope = rememberCoroutineScope()
    val currentVoice by rememberUpdatedState(voice)

    val isModelLoaded by model.isModelLoaded.collectAsState()
    val isRecording by model.isRecording.collectAsState()
    val isResponding by model.isResponding.collectAsState()
    val holdToTalk by model.holdToTalk.collectAsState()
    // One mode at a time: an older saved pair with both on is hold to talk.
    val liveConversation = model.liveConversation.collectAsState().value && !holdToTalk
    val isSpeaking by voice.isSpeaking.collectAsState()
    val noiseFilter by model.noiseFilter.collectAsState()
    val interruptStrength by model.interruptStrength.collectAsState()

    // The user's noise filter and interrupt strength (the feature's own settings); they apply from the next frame.
    LaunchedEffect(noiseFilter, interruptStrength) {
        audioService.noiseFilter = AudioInputService.sliderScale(noiseFilter)
        audioService.interruptStrength = AudioInputService.sliderScale(interruptStrength)
    }

    state.onInterrupt = {
        currentVoice.stop()
        if (model.isResponding.value) model.cancelResponse()
    }
    // Letting go of the orb ends the recording; it is sent like a turn that ended on a pause.
    state.onHoldEnd = {
        if (model.isRecording.value) model.setRecording(false)
    }
    state.stopListening = {
        if (model.isRecording.value) {
            state.isManualStopping = true
            model.setRecording(false)
        }
        model.clearCurrentAudioInput()
    }

    val audioPermissionLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        state.hasAudioPermission = granted
        if (granted && state.isChatActive) model.setRecording(true)
        else if (!granted) state.isChatActive = false
    }
    state.onStart = {
        if (!state.hasAudioPermission) audioPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
    }

    LaunchedEffect(Unit) {
        state.hasAudioPermission = audioService.hasAudioPermission()
        audioService.useEchoCanceler = true
        // The barge-in gate works as in VibeVoice with its usual voice (the system TTS, whose level can't be read): it
        // learns the echo from the microphone. A model that speaks itself (LFM3 Audio / Omni, in VibeVoice and Live
        // Camera) uses that same threshold; its level only drives the orb.
        audioService.echoReference = {
            val voice = currentVoice
            if (voice is com.llmhub.llmhub.ui.components.VoicePcmPlayer) {
                if (voice.isSpeaking.value) -1f else 0f
            } else voice.outputLevel()
        }
        audioService.onRecordingAutoStopped = {
            state.isAutoStopping = true
            model.setRecording(false)
        }
        audioService.onSpeechStarted = {
            if (currentVoice.isSpeaking.value || model.isResponding.value) {
                android.util.Log.d("HandsFreeVoice", "Barge-in: the user spoke over the reply")
                state.interruptReply()
            }
        }
    }

    // Hold to talk records all of the hold: no waiting for the voice, no ending on a pause.
    LaunchedEffect(holdToTalk) {
        audioService.waitForSpeech = !holdToTalk
        audioService.silenceAutoStopEnabled = !holdToTalk
        if (!holdToTalk) state.isHolding = false
    }

    // The reply's own voice must not count as the user talking.
    LaunchedEffect(isSpeaking, isResponding) {
        audioService.echoGuard = isSpeaking || isResponding
    }

    // Live conversation plays the reply as call audio, with the echo canceller on the microphone.
    LaunchedEffect(liveConversation, voice) {
        voice.voiceCall = liveConversation
        audioService.useEchoCanceler = liveConversation
    }

    // Not live: the microphone is closed while the reply plays (it can't interrupt itself).
    LaunchedEffect(isSpeaking, liveConversation) {
        if (!liveConversation && isSpeaking && isRecording) {
            state.isManualStopping = true
            model.setRecording(false)
        }
    }

    // Leaving the app (or locking the screen) pauses the conversation: the microphone closes and the reply stops.
    // Tapping the orb carries on.
    val lifecycleOwner = androidx.lifecycle.compose.LocalLifecycleOwner.current
    DisposableEffect(lifecycleOwner) {
        val observer = androidx.lifecycle.LifecycleEventObserver { _, event ->
            if (event == androidx.lifecycle.Lifecycle.Event.ON_STOP && state.isChatActive) {
                state.interruptReply()
                state.isPaused = true
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    LaunchedEffect(isRecording) {
        if (isRecording && state.hasAudioPermission) {
            // Live transcription: the recognizer hears the microphone while the user speaks.
            audioService.onPcmChunk = if (model.startLive()) model::feedLive else null
            audioService.maxDurationMs = model.maxTurnMs
            if (!audioService.startRecording()) {
                audioService.onPcmChunk = null
                model.cancelLive()
                model.setRecording(false)
            }
        } else if (!isRecording) {
            if (audioService.isRecording() || state.isAutoStopping) {
                val data = audioService.stopRecording()
                audioService.onPcmChunk = null
                state.isAutoStopping = false
                if (state.isManualStopping) {
                    state.isManualStopping = false
                    model.setAudioData(null)
                    model.cancelLive()
                    return@LaunchedEffect
                }
                // Ignore empty or too short clips to avoid loop churn.
                if (data != null && data.size > 640) {
                    model.setAudioData(data)
                    if (model.isModelLoaded.value && !model.isResponding.value) {
                        // The live transcript is the turn; otherwise the recording is sent.
                        if (!model.finishLiveTurn()) model.sendVoiceTurn()
                    } else {
                        model.cancelLive()
                    }
                } else {
                    model.setAudioData(null)
                    model.cancelLive()
                }
            }
        }
    }

    // Listens whenever it is the user's turn, and in a live conversation also while the reply plays (barge-in);
    // not while the model is still working out its reply.
    // Hold to talk: only while the orb is held (holding stopped the reply).
    LaunchedEffect(isModelLoaded, state.isChatActive, state.isPaused, isRecording, isResponding, isSpeaking,
        state.hasAudioPermission, state.isAutoStopping, holdListening, liveConversation, holdToTalk, state.isHolding) {
        val turnFree = if (holdToTalk) state.isHolding && !isResponding && !isSpeaking
            else if (liveConversation) (!isResponding || isSpeaking) else (!isResponding && !isSpeaking)
        if (isModelLoaded && state.isChatActive && !state.isPaused && state.hasAudioPermission && !isRecording &&
            turnFree && !state.isAutoStopping && !holdListening
        ) {
            model.setRecording(true)
        }
    }

    LaunchedEffect(state.isPaused) {
        if (state.isPaused && isRecording) {
            state.isManualStopping = true
            model.setRecording(false)
        }
    }

    LaunchedEffect(isModelLoaded, state.isChatActive) {
        if (!isModelLoaded) {
            state.isChatActive = false
            model.setRecording(false)
        }
        if (!state.isChatActive) {
            state.isPaused = false
            if (model.isRecording.value) state.isManualStopping = true
            model.setRecording(false)
        }
    }

    // Safety valve: a voice stuck after the reply is stopped so listening can continue.
    LaunchedEffect(isSpeaking, isResponding, state.isChatActive) {
        if (state.isChatActive && isSpeaking && !isResponding) {
            delay(90000)
            if (state.isChatActive && currentVoice.isSpeaking.value && !model.isResponding.value) currentVoice.stop()
        }
    }

    // During a live conversation the device runs in call mode (like a speakerphone call), so its echo canceller
    // removes the reply from the microphone and the user can talk over it. Not while paused.
    val callAudio = state.isChatActive && liveConversation && !state.isPaused
    DisposableEffect(callAudio) {
        val audioManager = context.getSystemService(AudioManager::class.java)
        if (callAudio) enterVoiceCallAudio(audioManager)
        onDispose { if (callAudio) leaveVoiceCallAudio(audioManager) }
    }

    DisposableEffect(Unit) {
        onDispose {
            audioService.onPcmChunk = null
            audioService.onSpeechStarted = null
            audioService.onRecordingAutoStopped = null
            audioService.echoReference = null
            model.cancelLive()
            if (audioService.isRecording()) coroutineScope.launch { audioService.stopRecording() }
            currentVoice.stop()
        }
    }
    return state
}

/**
 * The conversation's face: the orb (tap to start, interrupt or pause), its status line, what the user said and the
 * reply. [orbTag] keeps each screen's test tag.
 */
@Composable
fun ColumnScope.VoiceConversationStage(
    state: HandsFreeVoiceState,
    voice: ReplyVoice,
    orbState: VoiceOrbState,
    liveConversation: Boolean,
    transcription: String,
    replyText: String,
    orbSize: Dp = 280.dp,
    orbTag: String = "vibevoice_globe",
    replyTag: String = "vibevoice_reply",
    onOrbTap: () -> Unit,
    replyActions: (@Composable () -> Unit)? = null,
    holdToTalk: Boolean = false,
) {
    // Hold to talk: the orb listens while pressed, and waits for a press otherwise.
    val waitingForHold = holdToTalk && !state.isHolding &&
        (orbState == VoiceOrbState.Idle || orbState == VoiceOrbState.Listening || orbState == VoiceOrbState.Paused)
    VoiceOrb(
        state = orbState,
        level = {
            if (orbState == VoiceOrbState.Speaking) voice.outputLevel()
            else if (orbState == VoiceOrbState.Listening && !waitingForHold) state.audioService.audioLevel.value
            else 0f
        },
        modifier = Modifier
            .size(orbSize)
            .clip(CircleShape)
            .testTag(orbTag)
            .semantics { stateDescription = if (waitingForHold) "hold" else orbState.name.lowercase() }
            .then(
                if (holdToTalk) Modifier.pointerInput(Unit) {
                    detectTapGestures(onPress = {
                        state.holdStart()
                        try { tryAwaitRelease() } finally { state.holdEnd() }
                    })
                } else Modifier.clickable(interactionSource = remember { MutableInteractionSource() }, indication = null) { onOrbTap() }
            )
    )

    Spacer(modifier = Modifier.height(8.dp))
    Text(
        text = stringResource(
            if (waitingForHold) R.string.vibevoice_hold_to_talk else when (orbState) {
                VoiceOrbState.Idle -> R.string.vibevoice_tap_to_start
                VoiceOrbState.Listening -> R.string.vibevoice_listening
                VoiceOrbState.Thinking -> R.string.vibevoice_thinking
                VoiceOrbState.Speaking -> R.string.vibevoice_speaking
                VoiceOrbState.Paused -> R.string.vibevoice_paused
            }
        ),
        style = MaterialTheme.typography.titleMedium,
        color = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.85f),
        textAlign = TextAlign.Center
    )
    if (orbState == VoiceOrbState.Speaking && liveConversation) {
        Text(
            text = stringResource(R.string.vibevoice_interrupt_hint),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.5f),
            textAlign = TextAlign.Center,
            modifier = Modifier.padding(top = 4.dp)
        )
    }

    if (transcription.isNotBlank()) {
        Spacer(modifier = Modifier.height(16.dp))
        Text(
            text = transcription,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.55f),
            textAlign = TextAlign.Center,
            modifier = Modifier.padding(horizontal = 32.dp).fillMaxWidth()
        )
    }

    if (replyText.isNotBlank()) {
        Spacer(modifier = Modifier.height(20.dp))
        Card(
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.7f)),
            shape = RoundedCornerShape(22.dp),
            modifier = Modifier.fillMaxWidth().weight(1f, fill = false)
        ) {
            Column(modifier = Modifier.padding(16.dp).fillMaxWidth()) {
                val scrollState = rememberScrollState()
                FollowBottomWhileStreaming(scrollState, true)
                Box(
                    modifier = Modifier
                        .weight(1f, fill = false)
                        .verticalScroll(scrollState, reverseScrolling = true) // anchored to the bottom while text streams, as in AI Chat
                ) {
                    Text(text = replyText, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.testTag(replyTag))
                }
                if (replyActions != null) {
                    Spacer(modifier = Modifier.height(4.dp))
                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) { replyActions() }
                }
            }
        }
    }
}

/** Mute the microphone, or end the conversation. */
@Composable
fun VoiceConversationControls(state: HandsFreeVoiceState, modifier: Modifier = Modifier, tagPrefix: String = "vibevoice") {
    Row(
        modifier = modifier,
        horizontalArrangement = Arrangement.spacedBy(28.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        FilledTonalIconButton(
            onClick = { state.isPaused = !state.isPaused },
            modifier = Modifier.size(64.dp).testTag("${tagPrefix}_pause")
        ) {
            Icon(
                imageVector = if (state.isPaused) Icons.Default.Mic else Icons.Default.MicOff,
                contentDescription = stringResource(if (state.isPaused) R.string.vibevoice_resume_mic else R.string.vibevoice_pause_mic),
                modifier = Modifier.size(28.dp)
            )
        }
        FilledTonalIconButton(
            onClick = { state.end() },
            colors = IconButtonDefaults.filledTonalIconButtonColors(
                containerColor = MaterialTheme.colorScheme.errorContainer,
                contentColor = MaterialTheme.colorScheme.onErrorContainer
            ),
            modifier = Modifier.size(64.dp).testTag("${tagPrefix}_end")
        ) {
            Icon(Icons.Default.Close, contentDescription = stringResource(R.string.vibevoice_end), modifier = Modifier.size(28.dp))
        }
    }
}

/**
 * The conversation mode of a voice screen's settings sheet: take turns (the microphone closes while the reply plays),
 * live conversation (talking over the reply interrupts it) or hold to talk (listens only while the orb is held).
 * [onSelect] gets (live, hold); at most one of them is true.
 */
@Composable
fun VoiceModeSelector(live: Boolean, hold: Boolean, onSelect: (live: Boolean, hold: Boolean) -> Unit, tagPrefix: String = "vibevoice") {
    Column(modifier = Modifier.fillMaxWidth().padding(top = 16.dp).selectableGroup()) {
        Text(text = stringResource(R.string.vibevoice_mode), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
        val modes = listOf(
            Triple(R.string.vibevoice_mode_turns, R.string.vibevoice_mode_turns_desc, false to false),
            Triple(R.string.vibevoice_live_conversation, R.string.vibevoice_mode_live_desc, true to false),
            Triple(R.string.vibevoice_hold_to_talk, R.string.vibevoice_hold_to_talk_desc, false to true),
        )
        val tags = listOf("turns", "live", "hold")
        modes.forEachIndexed { index, (title, desc, mode) ->
            val selected = if (hold) mode.second else (live == mode.first && !mode.second)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .selectable(selected = selected, role = Role.RadioButton, onClick = { onSelect(mode.first, mode.second) })
                    .padding(vertical = 8.dp)
                    .testTag("${tagPrefix}_mode_${tags[index]}"),
                verticalAlignment = Alignment.Top
            ) {
                RadioButton(selected = selected, onClick = null)
                Column(modifier = Modifier.weight(1f).padding(start = 12.dp)) {
                    Text(text = stringResource(title), style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.Medium)
                    Text(
                        text = stringResource(desc),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
        }
    }
}

/**
 * The listening sliders under the conversation mode: the noise filter (not in hold to talk, which records the whole
 * hold) and the interrupt strength (live conversation only, the one mode that can be interrupted).
 */
@Composable
fun VoiceSensitivitySliders(
    model: HandsFreeVoiceModel,
    live: Boolean,
    hold: Boolean,
    tagPrefix: String = "vibevoice",
) {
    val noiseFilter by model.noiseFilter.collectAsState()
    val interruptStrength by model.interruptStrength.collectAsState()
    if (!hold) {
        VoiceLevelSlider(
            title = R.string.voice_noise_filter,
            description = R.string.voice_noise_filter_desc,
            low = R.string.voice_noise_filter_low,
            high = R.string.voice_noise_filter_high,
            value = noiseFilter,
            onChange = model::setNoiseFilter,
            tag = "${tagPrefix}_noise_filter",
        )
    }
    if (live && !hold) {
        VoiceLevelSlider(
            title = R.string.voice_interrupt_strength,
            description = R.string.voice_interrupt_strength_desc,
            low = R.string.voice_interrupt_strength_low,
            high = R.string.voice_interrupt_strength_high,
            value = interruptStrength,
            onChange = model::setInterruptStrength,
            tag = "${tagPrefix}_interrupt_strength",
        )
    }
}

@Composable
private fun VoiceLevelSlider(
    title: Int,
    description: Int,
    low: Int,
    high: Int,
    value: Float,
    onChange: (Float) -> Unit,
    tag: String,
) {
    Column(modifier = Modifier.fillMaxWidth().padding(top = 16.dp)) {
        Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(
                text = stringResource(title),
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold,
                modifier = Modifier.weight(1f)
            )
            if (value != 0.5f) {
                androidx.compose.material3.TextButton(onClick = { onChange(0.5f) }) {
                    Text(stringResource(R.string.voice_level_reset))
                }
            }
        }
        Text(
            text = stringResource(description),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
        androidx.compose.material3.Slider(
            value = value,
            onValueChange = { onChange(kotlin.math.round(it * 10f) / 10f) },
            valueRange = 0f..1f,
            steps = 9,
            modifier = Modifier.fillMaxWidth().testTag(tag)
        )
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(stringResource(low), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text(stringResource(high), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

private val HEADSET_TYPES = setOf(
    AudioDeviceInfo.TYPE_WIRED_HEADSET,
    AudioDeviceInfo.TYPE_WIRED_HEADPHONES,
    AudioDeviceInfo.TYPE_USB_HEADSET,
    AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
    AudioDeviceInfo.TYPE_BLE_HEADSET,
)

/** Call mode on the loudspeaker, or on a connected headset. */
private fun enterVoiceCallAudio(audioManager: AudioManager) {
    audioManager.mode = AudioManager.MODE_IN_COMMUNICATION
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        val devices = audioManager.availableCommunicationDevices
        val device = devices.firstOrNull { it.type in HEADSET_TYPES }
            ?: devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
        if (device != null) audioManager.setCommunicationDevice(device)
    } else {
        val outputs = audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
        @Suppress("DEPRECATION")
        audioManager.isSpeakerphoneOn = outputs.none { it.type in HEADSET_TYPES }
    }
}

private fun leaveVoiceCallAudio(audioManager: AudioManager) {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        audioManager.clearCommunicationDevice()
    } else {
        @Suppress("DEPRECATION")
        audioManager.isSpeakerphoneOn = false
    }
    audioManager.mode = AudioManager.MODE_NORMAL
}
