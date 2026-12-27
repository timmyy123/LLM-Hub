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
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.MicOff
import androidx.compose.material.icons.filled.GetApp
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.ModelTraining
import androidx.compose.material.icons.filled.Person
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.VolumeUp
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExposedDropdownMenuBox
import androidx.compose.material3.ExposedDropdownMenuDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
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
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.llmhub.llmhub.LlmHubApplication
import com.llmhub.llmhub.R
import com.llmhub.llmhub.components.ModelSelectorCard
import com.llmhub.llmhub.components.VoiceOrb
import com.llmhub.llmhub.components.VoiceOrbState
import com.llmhub.llmhub.data.CreatorEntity
import com.llmhub.llmhub.data.isLfm3
import com.llmhub.llmhub.data.isLfm3Omni
import com.llmhub.llmhub.debug.ScreenshotHooks
import com.llmhub.llmhub.ui.components.AudioInputService
import com.llmhub.llmhub.ui.components.TtsService
import com.llmhub.llmhub.ui.components.ReplyVoice
import com.llmhub.llmhub.components.VoiceModeSelector
import com.llmhub.llmhub.components.VoiceConversationControls
import com.llmhub.llmhub.components.VoiceConversationStage
import com.llmhub.llmhub.components.rememberHandsFreeVoice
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
    val holdToTalk by viewModel.holdToTalk.collectAsState()
    val creators by viewModel.creators.collectAsState()
    val selectedCreatorId by viewModel.selectedCreatorId.collectAsState()

    val context = LocalContext.current
    val isPremium by (context.applicationContext as LlmHubApplication).billingManager.isPremium.collectAsState(initial = false)

    val snackbarHostState = remember { SnackbarHostState() }

    val ttsService = remember { TtsService(context, isTranslationFeature = false, voiceCall = true) }
    // LFM3 Audio / Omni speak for themselves: their speech plays instead of a TTS voice.
    val usesModelSpeech by viewModel.usesModelSpeech.collectAsState()
    val audioBackend by viewModel.audioBackend.collectAsState()
    val replyVoice: ReplyVoice = if (usesModelSpeech) viewModel.speechPlayer else ttsService
    val isTtsSpeaking by replyVoice.isSpeaking.collectAsState()

    var showSettingsSheet by remember { mutableStateOf(false) }
    // Debug screenshot hook: a scripted transcript turn ran, so don't auto re-record afterwards.
    var isScriptedTurn by remember { mutableStateOf(false) }
    // Debug screenshot mock mode: the turn shown is the mock entry for the language the screen is drawn in.
    if (ScreenshotHooks.mockActive()) {
        val screenLanguage = ScreenshotHooks.screenLanguage()
        LaunchedEffect(screenLanguage) { viewModel.showScreenshotMock(screenLanguage) }
    }
    val settingsSheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)

    val voice = rememberHandsFreeVoice(viewModel, replyVoice, holdListening = showSettingsSheet || isScriptedTurn)
    val isChatActive = voice.isChatActive

    val latestAssistantText = conversationTurns.lastOrNull()?.assistantText.orEmpty()
    val orbState = voice.orbState(isResponding, isTtsSpeaking)

    LaunchedEffect(loadError) {
        loadError?.let {
            snackbarHostState.showSnackbar(it)
            viewModel.clearError()
        }
    }

    // A text reply is spoken by the TTS voice as it streams (not for a model that speaks itself).
    var streamedTtsIndex by remember { mutableStateOf(0) }
    var lastCompletedReply by remember { mutableStateOf("") }
    LaunchedEffect(latestAssistantText, isResponding, isChatActive, usesModelSpeech) {
        if (usesModelSpeech) {
            streamedTtsIndex = latestAssistantText.length
            if (!isResponding && latestAssistantText.isNotBlank()) lastCompletedReply = latestAssistantText
            return@LaunchedEffect
        }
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

    DisposableEffect(Unit) {
        onDispose {
            ttsService.stop()
            ttsService.shutdown()
            viewModel.speechPlayer.stop()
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
                    VoiceConversationStage(
                        state = voice,
                        voice = replyVoice,
                        orbState = orbState,
                        liveConversation = liveConversation,
                        transcription = transcription,
                        replyText = latestAssistantText,
                        onOrbTap = {
                            val scriptedTranscript = ScreenshotHooks.activeVibeVoiceTranscript()
                            if (!isChatActive && scriptedTranscript != null) {
                                // Debug-only: skip recording/ASR, reply to a fixed transcript once.
                                voice.isChatActive = true
                                isScriptedTurn = true
                                viewModel.sendVoiceTurn(transcriptOverride = scriptedTranscript)
                            } else {
                                if (!isChatActive) isScriptedTurn = false
                                voice.onOrbTap(isResponding, isTtsSpeaking)
                            }
                        },
                        replyActions = if (usesModelSpeech) null else {
                            {
                                IconButton(onClick = {
                                    if (isTtsSpeaking) ttsService.stop() else ttsService.speak(lastCompletedReply.ifBlank { latestAssistantText })
                                }) {
                                    Icon(Icons.Default.VolumeUp, contentDescription = null)
                                }
                            }
                        },
                        holdToTalk = holdToTalk,
                    )
                }

                // Hands-free controls: mute the microphone, or end the conversation.
                if (isChatActive) {
                    VoiceConversationControls(
                        state = voice,
                        modifier = Modifier.align(Alignment.BottomCenter).padding(bottom = 28.dp)
                    )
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
                        voice.isChatActive = false
                        viewModel.loadModel()
                    },
                    onUnloadModel = {
                        replyVoice.stop()
                        viewModel.unloadModel()
                    },
                    filterMultimodalOnly = false,
                    // LFM3 Audio / Omni list their own hearing first (as Gemma does), then the speech recognizers.
                    voiceModels = availableAsrModels,
                    selectedVoiceModel = selectedVoiceModel,
                    onVoiceModelSelected = { viewModel.selectVoiceModel(it) },
                    selectedAsrBackend = selectedAsrBackend,
                    onAsrBackendSelected = { viewModel.selectAsrBackend(it) },
                    llmModelLabel = stringResource(R.string.llm_model),
                    voiceModelLabel = stringResource(R.string.voice_model),
                    backendLabel = stringResource(R.string.llm_model_backend),
                    flashStreamingState = flashStreamingVoice,
                    // LFM3 Audio / Omni hearing for itself: where its audio runs, as in Live Camera.
                    backendExtraContent = if (usesModelSpeech) {
                        {
                            selectedModel?.let { model ->
                                AudioBackendSelector(model = model, selected = audioBackend,
                                    onSelected = viewModel::selectAudioBackend, tagPrefix = "vibevoice")
                            }
                        }
                    } else null,
                )

                CreatorSelector(
                    creators = creators,
                    selected = creators.find { it.id == selectedCreatorId },
                    enabled = !isLoadingModel,
                    onSelected = { creator ->
                        if (creator?.id != selectedCreatorId) replyVoice.stop()
                        viewModel.selectCreator(creator)
                    },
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

                if (!usesModelSpeech && com.llmhub.llmhub.data.AsrModels.supportsLive(selectedVoiceModel)) {
                    com.llmhub.llmhub.screens.LiveTranscriptionSwitch(liveEnabled, viewModel::setLiveEnabled)
                }

                VoiceModeSelector(liveConversation, holdToTalk, viewModel::setConversationMode)
                com.llmhub.llmhub.components.VoiceSensitivitySliders(viewModel, liveConversation, holdToTalk)

                // Thinking toggle (LFM3 thinks before it answers; the thinking is never spoken)
                if (selectedModel?.isLfm3() == true && selectedModel?.isLfm3Omni() != true && !usesModelSpeech) {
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

/** Who the user talks to: VibeVoice itself ([selected] null) or one of their saved creAItors. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun CreatorSelector(
    creators: List<CreatorEntity>,
    selected: CreatorEntity?,
    enabled: Boolean,
    onSelected: (CreatorEntity?) -> Unit,
) {
    var expanded by remember { mutableStateOf(false) }
    val none = stringResource(R.string.vibevoice_creator_none)
    val featureName = stringResource(R.string.feature_creator_generation)
    ExposedDropdownMenuBox(
        expanded = expanded,
        onExpandedChange = { if (enabled) expanded = !expanded },
        modifier = Modifier.padding(top = 16.dp).testTag("vibevoice_creator"),
    ) {
        OutlinedTextField(
            value = selected?.let { "${it.icon}  ${it.name}" } ?: none,
            onValueChange = {},
            readOnly = true,
            enabled = enabled,
            singleLine = true,
            label = { Text(featureName) },
            supportingText = { Text(stringResource(R.string.vibevoice_creator_desc, featureName)) },
            leadingIcon = { Icon(Icons.Default.Person, contentDescription = null) },
            trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = expanded) },
            modifier = Modifier.fillMaxWidth().menuAnchor(),
            colors = ExposedDropdownMenuDefaults.outlinedTextFieldColors(),
            shape = RoundedCornerShape(16.dp),
        )
        ExposedDropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            (listOf<CreatorEntity?>(null) + creators).forEach { creator ->
                DropdownMenuItem(
                    text = {
                        Text(
                            text = creator?.let { "${it.icon}  ${it.name}" } ?: none,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    },
                    onClick = {
                        expanded = false
                        onSelected(creator)
                    },
                    trailingIcon = {
                        if (creator?.id == selected?.id) {
                            Icon(Icons.Default.CheckCircle, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                        }
                    },
                )
            }
        }
    }
}
