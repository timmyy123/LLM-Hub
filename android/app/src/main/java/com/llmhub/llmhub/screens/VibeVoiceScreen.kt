package com.llmhub.llmhub.screens

import android.os.Build
import android.media.AudioManager
import android.media.AudioDeviceInfo
import android.Manifest
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.MicOff
import androidx.compose.material.icons.filled.GetApp
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.ModelTraining
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.VolumeUp
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.key
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.llmhub.llmhub.LlmHubApplication
import com.llmhub.llmhub.R
import com.llmhub.llmhub.components.ModelSelectorCard
import com.llmhub.llmhub.components.VoiceOrb
import com.llmhub.llmhub.components.VoiceOrbState
import com.llmhub.llmhub.data.isLfm3
import com.llmhub.llmhub.debug.ScreenshotHooks
import com.llmhub.llmhub.ui.components.AudioInputService
import com.llmhub.llmhub.ui.components.TtsService
import com.llmhub.llmhub.viewmodels.VibeVoiceViewModel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun VibeVoiceScreen(
    onNavigateBack: () -> Unit,
    onNavigateToModels: () -> Unit,
    viewModel: VibeVoiceViewModel = viewModel()
) {
    val availableLlmModels by viewModel.availableLlmModels.collectAsState()
    val availableAsrModels by viewModel.availableAsrModels.collectAsState()
    val selectedModel by viewModel.selectedModel.collectAsState()
    val flashStreamingVoice = com.llmhub.llmhub.components.rememberFlashStreamingState(selectedModel, com.llmhub.llmhub.data.ConfigScope.VIBE_VOICE)
    val enableThinking by viewModel.enableThinking.collectAsState()
    val selectedVoiceModel by viewModel.selectedVoiceModel.collectAsState()
    val hasRequiredModels by viewModel.hasRequiredModels.collectAsState()
    val selectedBackend by viewModel.selectedBackend.collectAsState()
    val selectedNpuDeviceId by viewModel.selectedNpuDeviceId.collectAsState()
    val selectedAsrBackend by viewModel.selectedAsrBackend.collectAsState()
    val isLoadingModel by viewModel.isLoadingModel.collectAsState()
    val isModelLoaded by viewModel.isModelLoaded.collectAsState()
    val isRecording by viewModel.isRecording.collectAsState()
    val isResponding by viewModel.isResponding.collectAsState()
    val loadError by viewModel.loadError.collectAsState()
    val conversationTurns by viewModel.conversationTurns.collectAsState()
    val transcription by viewModel.transcription.collectAsState()
    val liveEnabled by viewModel.liveEnabled.collectAsState()
    val liveConversation by viewModel.liveConversation.collectAsState()

    val context = LocalContext.current
    val isPremium by (context.applicationContext as LlmHubApplication).billingManager.isPremium.collectAsState(initial = false)

    val snackbarHostState = remember { SnackbarHostState() }
    val coroutineScope = rememberCoroutineScope()

    val audioService = remember { AudioInputService(context) }
    val ttsService = remember { TtsService(context, isTranslationFeature = false, voiceCall = true) }
    val isTtsSpeaking by ttsService.isSpeaking.collectAsState()

    var recordedAudioData by remember { mutableStateOf<ByteArray?>(null) }
    var isAutoStopping by remember { mutableStateOf(false) }
    var isManualStopping by remember { mutableStateOf(false) }
    var isChatActive by remember { mutableStateOf(false) }
    var hasAudioPermission by remember { mutableStateOf(false) }
    var showSettingsSheet by remember { mutableStateOf(false) }
    // Debug screenshot hook: a scripted transcript turn ran, so don't auto re-record afterwards.
    var isScriptedTurn by remember { mutableStateOf(false) }
    val settingsSheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)

    val latestAssistantText = conversationTurns.lastOrNull()?.assistantText.orEmpty()
    // Hands-free listening is paused by the user (the reply, if any, keeps playing).
    var isPaused by remember { mutableStateOf(false) }

    val orbState = when {
        !isChatActive -> VoiceOrbState.Idle
        isTtsSpeaking -> VoiceOrbState.Speaking
        isResponding -> VoiceOrbState.Thinking
        isPaused -> VoiceOrbState.Paused
        else -> VoiceOrbState.Listening
    }

    /** Stops the reply (voice and generation) so the user can talk; listening carries on. */
    fun interruptReply() {
        ttsService.stop()
        if (viewModel.isResponding.value) viewModel.cancelResponse()
    }

    val audioPermissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasAudioPermission = granted
        if (granted && isChatActive) {
            viewModel.setRecording(true)
        } else if (!granted) {
            isChatActive = false
        }
    }

    LaunchedEffect(Unit) {
        hasAudioPermission = audioService.hasAudioPermission()
        // Hands-free: the microphone waits for the user's voice, ends the turn on a pause, and keeps
        // listening while the reply plays so speaking over it interrupts it.
        audioService.waitForSpeech = true
        audioService.useEchoCanceler = true
        audioService.echoReference = { ttsService.outputLevel() }
        audioService.onRecordingAutoStopped = {
            isAutoStopping = true
            viewModel.setRecording(false)
        }
        audioService.onSpeechStarted = {
            if (ttsService.isSpeaking.value || viewModel.isResponding.value) {
                android.util.Log.d("VibeVoiceScreen", "Barge-in: the user spoke over the reply")
                interruptReply()
            }
        }
    }

    // The reply's own voice must not count as the user talking.
    LaunchedEffect(isTtsSpeaking, isResponding) {
        audioService.echoGuard = isTtsSpeaking || isResponding
    }

    // Live conversation plays the reply as call audio, with the echo canceller on the microphone.
    LaunchedEffect(liveConversation) {
        ttsService.voiceCall = liveConversation
        audioService.useEchoCanceler = liveConversation
    }

    // Not live: the microphone is closed while the reply plays (it can't interrupt itself).
    LaunchedEffect(isTtsSpeaking, liveConversation) {
        if (!liveConversation && isTtsSpeaking && isRecording) {
            isManualStopping = true
            viewModel.setRecording(false)
        }
    }

    // Leaving the app (or locking the screen) pauses the conversation: the microphone closes and
    // the reply stops. Tapping the orb carries on.
    val lifecycleOwner = androidx.lifecycle.compose.LocalLifecycleOwner.current
    val chatActiveNow by rememberUpdatedState(isChatActive)
    DisposableEffect(lifecycleOwner) {
        val observer = androidx.lifecycle.LifecycleEventObserver { _, event ->
            if (event == androidx.lifecycle.Lifecycle.Event.ON_STOP && chatActiveNow) {
                interruptReply()
                isPaused = true
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    LaunchedEffect(isRecording) {
        if (isRecording && hasAudioPermission) {
            // Live transcription: the recognizer hears the microphone while the user speaks.
            audioService.onPcmChunk = if (viewModel.startLive()) viewModel::feedLive else null
            val ok = audioService.startRecording()
            if (!ok) {
                audioService.onPcmChunk = null
                viewModel.cancelLive()
                viewModel.setRecording(false)
            }
        } else if (!isRecording) {
            if (audioService.isRecording() || isAutoStopping) {
                val data = audioService.stopRecording()
                audioService.onPcmChunk = null
                isAutoStopping = false

                if (isManualStopping) {
                    isManualStopping = false
                    recordedAudioData = null
                    viewModel.setAudioData(null)
                    viewModel.cancelLive()
                    return@LaunchedEffect
                }

                // Ignore empty/too-short clips to avoid loop churn.
                if (data != null && data.size > 640) {
                    recordedAudioData = data
                    viewModel.setAudioData(data)
                    if (isModelLoaded && !isResponding) {
                        // The live transcript is the turn; otherwise transcribe the recording now.
                        if (!viewModel.finishLiveTurn()) viewModel.sendVoiceTurn()
                    } else {
                        viewModel.cancelLive()
                    }
                } else {
                    recordedAudioData = null
                    viewModel.setAudioData(null)
                    viewModel.cancelLive()
                }
            }
        }
    }

    // Hands-free loop: when model is loaded and system is idle, auto-start listening.
    // Listens whenever it is the user's turn, and also while the reply plays (barge-in); not while the
    // model is still working out its reply.
    LaunchedEffect(isModelLoaded, isChatActive, isPaused, isRecording, isResponding, isTtsSpeaking, hasAudioPermission, isAutoStopping, showSettingsSheet, liveConversation) {
        if (
            isModelLoaded &&
            isChatActive &&
            !isPaused &&
            hasAudioPermission &&
            !isRecording &&
            // Live: also while the reply plays (barge-in). Not live: only once the reply is over.
            (if (liveConversation) (!isResponding || isTtsSpeaking) else (!isResponding && !isTtsSpeaking)) &&
            !isAutoStopping &&
            !showSettingsSheet &&
            !isScriptedTurn
        ) {
            viewModel.setRecording(true)
        }
    }

    LaunchedEffect(isPaused) {
        if (isPaused && isRecording) {
            isManualStopping = true
            viewModel.setRecording(false)
        }
    }

    LaunchedEffect(isModelLoaded, isChatActive) {
        if (!isModelLoaded) {
            isChatActive = false
            viewModel.setRecording(false)
        }
        if (!isChatActive) {
            isPaused = false
            if (isRecording) isManualStopping = true
            viewModel.setRecording(false)
        }
    }

    LaunchedEffect(loadError) {
        loadError?.let {
            snackbarHostState.showSnackbar(it)
            viewModel.clearError()
        }
    }

    LaunchedEffect(conversationTurns.size) {
        // Keep existing effect trigger in place for first turn insertion.
    }

    var streamedTtsIndex by remember { mutableStateOf(0) }
    var lastCompletedReply by remember { mutableStateOf("") }
    LaunchedEffect(latestAssistantText, isResponding, isChatActive) {
        if (!isChatActive) {
            // Hard stop when chat is manually inactive to block delayed TTS callbacks.
            ttsService.stop()
            streamedTtsIndex = latestAssistantText.length
            return@LaunchedEffect
        }

        if (isResponding) {
            if (latestAssistantText.length < streamedTtsIndex) {
                streamedTtsIndex = 0
            }
            if (latestAssistantText.length > streamedTtsIndex) {
                val delta = latestAssistantText.substring(streamedTtsIndex)
                streamedTtsIndex = latestAssistantText.length
                ttsService.addStreamingText(delta)
            }
        } else {
            ttsService.flushStreamingBuffer()
            if (latestAssistantText.isNotBlank()) {
                lastCompletedReply = latestAssistantText
            }
            streamedTtsIndex = latestAssistantText.length
        }
    }

    // Safety valve: if TTS gets stuck after generation, stop it so hands-free listening can continue.
    LaunchedEffect(isTtsSpeaking, isResponding, isChatActive) {
        if (isChatActive && isTtsSpeaking && !isResponding) {
            delay(90000)
            if (isChatActive && isTtsSpeaking && !isResponding) {
                ttsService.stop()
            }
        }
    }

    // During a conversation the device runs in call mode (like a speakerphone call), so its echo
    // canceller removes the reply from the microphone and the user can talk over it.
    // Only for live conversation, and not while paused (nothing plays or listens then).
    val callAudio = isChatActive && liveConversation && !isPaused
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
            viewModel.cancelLive()
            if (audioService.isRecording()) {
                coroutineScope.launch { audioService.stopRecording() }
            }
            if (isTtsSpeaking) {
                ttsService.stop()
            }
            ttsService.shutdown()
            viewModel.unloadModel()
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Text(
                        text = stringResource(R.string.feature_vibevoice),
                        style = MaterialTheme.typography.headlineSmall,
                        fontWeight = FontWeight.Bold
                    )
                },
                navigationIcon = {
                    IconButton(onClick = onNavigateBack) {
                        Icon(Icons.Default.ArrowBack, contentDescription = stringResource(R.string.back))
                    }
                },
                actions = {
                    IconButton(onClick = { showSettingsSheet = true }) {
                        Icon(Icons.Default.Tune, contentDescription = stringResource(R.string.feature_settings_title))
                    }
                }
            )
        },
        snackbarHost = { SnackbarHost(snackbarHostState) }
    ) { paddingValues ->
        if (!isModelLoaded) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .verticalScroll(rememberScrollState())
                    .padding(paddingValues)
                    .padding(32.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Icon(
                    imageVector = Icons.Default.ModelTraining,
                    contentDescription = null,
                    modifier = Modifier.size(80.dp),
                    tint = MaterialTheme.colorScheme.primary
                )
                Spacer(modifier = Modifier.height(24.dp))
                Text(
                    text = stringResource(
                        if (!hasRequiredModels) R.string.download_models
                        else R.string.vibevoice_load_model
                    ),
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                    textAlign = TextAlign.Center
                )
                Spacer(modifier = Modifier.height(12.dp))
                Text(
                    text = stringResource(
                        if (!hasRequiredModels) R.string.vibevoice_requires_models
                        else R.string.vibevoice_load_model_desc
                    ),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center
                )
                Spacer(modifier = Modifier.height(32.dp))
                FilledTonalButton(
                    onClick = {
                        if (!hasRequiredModels) onNavigateToModels()
                        else showSettingsSheet = true
                    },
                    modifier = Modifier.fillMaxWidth(0.6f)
                ) {
                    Icon(
                        imageVector = if (!hasRequiredModels) Icons.Default.GetApp else Icons.Default.Tune,
                        contentDescription = null
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        stringResource(
                            if (!hasRequiredModels) R.string.download_models
                            else R.string.feature_settings_title
                        )
                    )
                }
            }
        } else {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(paddingValues)
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(horizontal = 24.dp)
                        .padding(bottom = 112.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.Center
                ) {
                    VoiceOrb(
                        state = orbState,
                        level = {
                            if (orbState == VoiceOrbState.Speaking) ttsService.outputLevel()
                            else if (orbState == VoiceOrbState.Listening) audioService.audioLevel.value
                            else 0f
                        },
                        modifier = Modifier
                            .size(280.dp)
                            .clip(CircleShape)
                            .testTag("vibevoice_globe")
                            .semantics { stateDescription = orbState.name.lowercase() }
                            .clickable(
                                interactionSource = remember { MutableInteractionSource() },
                                indication = null
                            ) {
                                val scriptedTranscript = ScreenshotHooks.activeVibeVoiceTranscript()
                                if (!isChatActive && scriptedTranscript != null) {
                                    // Debug-only: skip recording/ASR, reply to a fixed transcript once.
                                    isChatActive = true
                                    isScriptedTurn = true
                                    viewModel.sendVoiceTurn(transcriptOverride = scriptedTranscript)
                                } else if (!isChatActive) {
                                    isScriptedTurn = false
                                    isPaused = false
                                    isChatActive = true
                                    if (!hasAudioPermission) {
                                        audioPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
                                    }
                                } else if (isTtsSpeaking || isResponding) {
                                    interruptReply()
                                } else {
                                    isPaused = !isPaused
                                }
                            }
                    )

                    Spacer(modifier = Modifier.height(8.dp))
                    Text(
                        text = stringResource(
                            when (orbState) {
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
                            modifier = Modifier
                                .padding(horizontal = 32.dp)
                                .fillMaxWidth()
                        )
                    }

                    if (latestAssistantText.isNotBlank()) {
                        Spacer(modifier = Modifier.height(20.dp))
                        Card(
                            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.7f)),
                            shape = RoundedCornerShape(22.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .weight(1f, fill = false)
                        ) {
                            Column(
                                modifier = Modifier
                                    .padding(16.dp)
                                    .fillMaxWidth()
                            ) {
                                val scrollState = rememberScrollState()
                                com.llmhub.llmhub.components.FollowBottomWhileStreaming(scrollState, true)
                                Box(
                                    modifier = Modifier
                                        .weight(1f, fill = false)
                                        .verticalScroll(scrollState, reverseScrolling = true) // anchored to the bottom while text streams, as in AI Chat
                                ) {
                                    Text(
                                        text = latestAssistantText,
                                        style = MaterialTheme.typography.bodyLarge,
                                        modifier = Modifier.testTag("vibevoice_reply")
                                    )
                                }
                                Spacer(modifier = Modifier.height(4.dp))
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.End
                                ) {
                                    IconButton(onClick = {
                                        if (isTtsSpeaking) ttsService.stop() else ttsService.speak(lastCompletedReply.ifBlank { latestAssistantText })
                                    }) {
                                        Icon(Icons.Default.VolumeUp, contentDescription = null)
                                    }
                                }
                            }
                        }
                    }
                }

                // Hands-free controls: mute the microphone, or end the conversation.
                if (isChatActive) {
                    Row(
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .padding(bottom = 28.dp),
                        horizontalArrangement = Arrangement.spacedBy(28.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        FilledTonalIconButton(
                            onClick = { isPaused = !isPaused },
                            modifier = Modifier.size(64.dp).testTag("vibevoice_pause")
                        ) {
                            Icon(
                                imageVector = if (isPaused) Icons.Default.Mic else Icons.Default.MicOff,
                                contentDescription = stringResource(if (isPaused) R.string.vibevoice_resume_mic else R.string.vibevoice_pause_mic),
                                modifier = Modifier.size(28.dp)
                            )
                        }
                        FilledTonalIconButton(
                            onClick = {
                                isChatActive = false
                                if (isRecording) {
                                    isManualStopping = true
                                    viewModel.setRecording(false)
                                }
                                viewModel.cancelResponse()
                                ttsService.stop()
                                recordedAudioData = null
                                viewModel.clearCurrentAudioInput()
                            },
                            colors = IconButtonDefaults.filledTonalIconButtonColors(
                                containerColor = MaterialTheme.colorScheme.errorContainer,
                                contentColor = MaterialTheme.colorScheme.onErrorContainer
                            ),
                            modifier = Modifier.size(64.dp).testTag("vibevoice_end")
                        ) {
                            Icon(
                                Icons.Default.Close,
                                contentDescription = stringResource(R.string.vibevoice_end),
                                modifier = Modifier.size(28.dp)
                            )
                        }
                    }
                }
            }
        }
    }

    if (showSettingsSheet) {
        ModalBottomSheet(
            onDismissRequest = { showSettingsSheet = false },
            sheetState = settingsSheetState
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp)
                    .padding(bottom = 32.dp)
                    .verticalScroll(rememberScrollState())
            ) {
                Text(
                    text = stringResource(R.string.feature_settings_title),
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.padding(bottom = 16.dp)
                )

                ModelSelectorCard(
                    models = availableLlmModels,
                    selectedModel = selectedModel,
                    selectedBackend = if (selectedModel != null) selectedBackend else null,
                    selectedNpuDeviceId = if (selectedModel != null) selectedNpuDeviceId else null,
                    isLoading = isLoadingModel,
                    isModelLoaded = isModelLoaded,
                    onModelSelected = { viewModel.selectModel(it) },
                    onBackendSelected = { backend, deviceId -> viewModel.selectBackend(backend, deviceId) },
                    onLoadModel = {
                        isChatActive = false
                        viewModel.loadModel()
                    },
                    onUnloadModel = {
                        if (isTtsSpeaking) {
                            ttsService.stop()
                        }
                        viewModel.unloadModel()
                    },
                    filterMultimodalOnly = false,
                    voiceModels = availableAsrModels,
                    selectedVoiceModel = selectedVoiceModel,
                    onVoiceModelSelected = { viewModel.selectVoiceModel(it) },
                    selectedAsrBackend = selectedAsrBackend,
                    onAsrBackendSelected = { viewModel.selectAsrBackend(it) },
                    llmModelLabel = stringResource(R.string.llm_model),
                    voiceModelLabel = stringResource(R.string.voice_model),
                    backendLabel = stringResource(R.string.llm_model_backend),
                    flashStreamingState = flashStreamingVoice
                )

                // Flash streaming (MoE GGUF models only)
                if (flashStreamingVoice.isMoe) {
                    Box(modifier = Modifier.padding(top = 16.dp)) {
                        com.llmhub.llmhub.components.GpuLayersModelSlider(
                            selectedModel, com.llmhub.llmhub.data.ConfigScope.VIBE_VOICE,
                            onAccelerator = selectedBackend == com.llmhub.llmhub.inference.LlmBackend.GPU, flashStreaming = flashStreamingVoice,
                            onChanged = { if (isModelLoaded) viewModel.unloadModel() }
                        )
                        com.llmhub.llmhub.components.FlashStreamingModelSwitch(selectedModel, com.llmhub.llmhub.data.ConfigScope.VIBE_VOICE, flashStreamingVoice)
                    }
                }

                if (com.llmhub.llmhub.data.AsrModels.supportsLive(selectedVoiceModel)) {
                    com.llmhub.llmhub.screens.LiveTranscriptionSwitch(liveEnabled, viewModel::setLiveEnabled)
                }

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 16.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f).padding(end = 16.dp)) {
                        Text(
                            text = stringResource(R.string.vibevoice_live_conversation),
                            style = MaterialTheme.typography.bodyLarge,
                            fontWeight = FontWeight.Medium
                        )
                        Text(
                            text = stringResource(R.string.vibevoice_live_conversation_desc),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    Switch(
                        checked = liveConversation,
                        onCheckedChange = viewModel::setLiveConversation,
                        modifier = Modifier.testTag("vibevoice_live_toggle")
                    )
                }

                // Thinking toggle (LFM3 thinks before it answers; the thinking is never spoken)
                if (selectedModel?.isLfm3() == true) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(top = 16.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = stringResource(R.string.enable_thinking),
                            style = MaterialTheme.typography.bodyLarge,
                            fontWeight = FontWeight.Medium
                        )
                        key(selectedModel?.name) {
                            Switch(
                                checked = enableThinking,
                                onCheckedChange = { viewModel.setEnableThinking(it) }
                            )
                        }
                    }
                }
            }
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
