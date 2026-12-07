package com.llmhub.llmhub.screens

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.VolumeUp
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.DeleteSweep
import androidx.compose.material.icons.filled.Forum
import androidx.compose.material.icons.filled.GetApp
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.SwapVert
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import com.llmhub.llmhub.R
import com.llmhub.llmhub.components.ModelSelectorCard
import com.llmhub.llmhub.data.ConfigScope
import com.llmhub.llmhub.debug.ScreenshotHooks
import com.llmhub.llmhub.viewmodels.LiveTranslatorLanguage
import com.llmhub.llmhub.viewmodels.LiveTranslatorViewModel
import com.llmhub.llmhub.viewmodels.LiveTranslatorViewModel.Phase
import com.llmhub.llmhub.viewmodels.LiveTranslatorViewModel.Side
import com.llmhub.llmhub.viewmodels.liveTranslatorLanguages

/**
 * The Translator's mode, the first choice in its settings sheet: text (typed, a photo or a recording) or a spoken
 * conversation between two people (LFM3 Omni, see [LiveTranslatorViewModel]).
 */
@Composable
internal fun TranslatorModeSelector(conversation: Boolean, onSelect: (Boolean) -> Unit) {
    Column(modifier = Modifier.fillMaxWidth().padding(bottom = 8.dp)) {
        Text(
            text = stringResource(R.string.live_translator_mode),
            style = MaterialTheme.typography.titleSmall,
            fontWeight = FontWeight.SemiBold
        )
        Row(modifier = Modifier.fillMaxWidth().selectableGroup()) {
            listOf(false to R.string.live_translator_mode_text, true to R.string.live_translator_title).forEach { (value, label) ->
                Row(
                    modifier = Modifier
                        .weight(1f)
                        .selectable(selected = conversation == value, role = Role.RadioButton, onClick = { onSelect(value) })
                        .padding(vertical = 8.dp)
                        .testTag(if (value) "translator_mode_conversation" else "translator_mode_text"),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    RadioButton(selected = conversation == value, onClick = null)
                    Text(text = stringResource(label), modifier = Modifier.padding(start = 8.dp))
                }
            }
        }
    }
}

/**
 * The Translator's body in conversation mode: the screen is split between two people. Each taps their own button and
 * speaks; the other reads and hears it in their language. Face to face, the top half is turned around for the person
 * across the table. [onOpenSettings] opens the Translator's settings sheet (where the model loads).
 */
@Composable
internal fun LiveTranslatorContent(
    viewModel: LiveTranslatorViewModel,
    snackbarHostState: SnackbarHostState,
    onOpenSettings: () -> Unit,
    onNavigateToModels: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val models by viewModel.models.collectAsState()
    val isModelLoaded by viewModel.isModelLoaded.collectAsState()
    val loadError by viewModel.loadError.collectAsState()
    val notice by viewModel.notice.collectAsState()
    val faceToFace by viewModel.faceToFace.collectAsState()

    // Debug screenshot mock mode: the conversation is the mock entry for the app's current language.
    if (ScreenshotHooks.mockActive()) {
        val appLanguage = ScreenshotHooks.activeLocaleOverride() ?: java.util.Locale.getDefault().toLanguageTag()
        LaunchedEffect(appLanguage) { viewModel.showScreenshotMock(appLanguage) }
    }

    var pendingSide by remember { mutableStateOf<Side?>(null) }
    val micPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        val side = pendingSide
        pendingSide = null
        if (granted && side != null) viewModel.onSpeakTapped(side)
    }
    fun speak(side: Side) {
        val scriptedUtterance = ScreenshotHooks.activeTranslatorUtterance()
        if (scriptedUtterance != null) {
            // Debug-only: skip the microphone, translate a fixed phrase.
            viewModel.translateScripted(side, scriptedUtterance)
            return
        }
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            viewModel.onSpeakTapped(side)
        } else {
            pendingSide = side
            micPermission.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    LaunchedEffect(loadError) {
        loadError?.let {
            snackbarHostState.showSnackbar(it)
            viewModel.clearError()
        }
    }
    LaunchedEffect(notice) {
        notice?.let {
            viewModel.clearNotice()
            snackbarHostState.showSnackbar(context.getString(it))
        }
    }

    if (!isModelLoaded) {
        val hasModel = models.isNotEmpty()
        Column(
            modifier = modifier
                .verticalScroll(rememberScrollState())
                .padding(32.dp),
            verticalArrangement = Arrangement.Center,
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Icon(Icons.Default.Forum, contentDescription = null, modifier = Modifier.size(80.dp), tint = MaterialTheme.colorScheme.primary)
            Spacer(modifier = Modifier.height(24.dp))
            Text(
                text = stringResource(if (hasModel) R.string.live_translator_load_model else R.string.download_models),
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold,
                textAlign = TextAlign.Center
            )
            Spacer(modifier = Modifier.height(12.dp))
            Text(
                text = stringResource(if (hasModel) R.string.live_translator_load_model_desc else R.string.live_translator_requires_model),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                textAlign = TextAlign.Center
            )
            Spacer(modifier = Modifier.height(32.dp))
            FilledTonalButton(
                onClick = { if (hasModel) onOpenSettings() else onNavigateToModels() },
                modifier = Modifier.fillMaxWidth(0.6f)
            ) {
                Icon(if (hasModel) Icons.Default.Tune else Icons.Default.GetApp, contentDescription = null)
                Spacer(modifier = Modifier.width(8.dp))
                Text(stringResource(if (hasModel) R.string.feature_settings_title else R.string.download_models))
            }
        }
    } else {
        Column(modifier = modifier) {
            ConversationHalf(
                side = Side.TOP,
                viewModel = viewModel,
                onSpeak = ::speak,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .graphicsLayer { rotationZ = if (faceToFace) 180f else 0f }
            )
            Box(modifier = Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
                HorizontalDivider()
                Surface(shape = CircleShape, color = MaterialTheme.colorScheme.surfaceVariant) {
                    IconButton(onClick = { viewModel.swapLanguages() }, modifier = Modifier.testTag("live_translator_swap")) {
                        Icon(Icons.Default.SwapVert, contentDescription = stringResource(R.string.live_translator_swap))
                    }
                }
            }
            ConversationHalf(
                side = Side.BOTTOM,
                viewModel = viewModel,
                onSpeak = ::speak,
                modifier = Modifier.weight(1f).fillMaxWidth()
            )
        }
    }
}

/** Conversation mode's part of the Translator's settings sheet: the model, its audio backend, the voice and the layout. */
@Composable
internal fun LiveTranslatorSettings(viewModel: LiveTranslatorViewModel) {
    val models by viewModel.models.collectAsState()
    val selectedModel by viewModel.selectedModel.collectAsState()
    val selectedBackend by viewModel.selectedBackend.collectAsState()
    val selectedNpuDeviceId by viewModel.selectedNpuDeviceId.collectAsState()
    val audioBackend by viewModel.audioBackend.collectAsState()
    val isLoadingModel by viewModel.isLoadingModel.collectAsState()
    val isModelLoaded by viewModel.isModelLoaded.collectAsState()
    val turns by viewModel.turns.collectAsState()
    val maleVoice by viewModel.maleVoice.collectAsState()
    val faceToFace by viewModel.faceToFace.collectAsState()

    Column(modifier = Modifier.fillMaxWidth()) {
        ModelSelectorCard(
            models = models,
            selectedModel = selectedModel,
            selectedBackend = if (selectedModel != null) selectedBackend else null,
            selectedNpuDeviceId = if (selectedModel != null) selectedNpuDeviceId else null,
            isLoading = isLoadingModel,
            isModelLoaded = isModelLoaded,
            onModelSelected = { viewModel.selectModel(it) },
            onBackendSelected = { backend, deviceId -> viewModel.selectBackend(backend, deviceId) },
            onLoadModel = { viewModel.loadModel() },
            onUnloadModel = { viewModel.unloadModel() },
            llmModelLabel = stringResource(R.string.llm_model),
            backendLabel = stringResource(R.string.llm_model_backend),
            configScope = ConfigScope.LIVE_TRANSLATOR,
            backendExtraContent = {
                selectedModel?.let { model ->
                    AudioBackendSelector(model = model, selected = audioBackend, onSelected = viewModel::selectAudioBackend)
                }
            },
        )

        Text(
            text = stringResource(R.string.live_translator_voice),
            style = MaterialTheme.typography.titleSmall,
            fontWeight = FontWeight.SemiBold,
            modifier = Modifier.padding(top = 16.dp)
        )
        Row(modifier = Modifier.fillMaxWidth().selectableGroup()) {
            listOf(false to R.string.live_translator_voice_female, true to R.string.live_translator_voice_male).forEach { (male, label) ->
                Row(
                    modifier = Modifier
                        .weight(1f)
                        .selectable(selected = maleVoice == male, role = Role.RadioButton, onClick = { viewModel.setMaleVoice(male) })
                        .padding(vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    RadioButton(selected = maleVoice == male, onClick = null)
                    Text(text = stringResource(label), modifier = Modifier.padding(start = 8.dp))
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth().padding(top = 8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(text = stringResource(R.string.live_translator_face_to_face), style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.Medium)
                Text(
                    text = stringResource(R.string.live_translator_face_to_face_desc),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            Switch(checked = faceToFace, onCheckedChange = viewModel::setFaceToFace, modifier = Modifier.testTag("live_translator_face_to_face"))
        }

        if (turns.isNotEmpty()) {
            TextButton(
                onClick = { viewModel.clearConversation() },
                modifier = Modifier.padding(top = 8.dp).testTag("live_translator_clear")
            ) {
                Icon(Icons.Default.DeleteSweep, contentDescription = null)
                Spacer(modifier = Modifier.width(8.dp))
                Text(stringResource(R.string.live_translator_clear))
            }
        }
    }
}

/** One person's half: their language, what was said to them (translated) and by them, and their speak button. */
@Composable
private fun ConversationHalf(
    side: Side,
    viewModel: LiveTranslatorViewModel,
    onSpeak: (Side) -> Unit,
    modifier: Modifier = Modifier,
) {
    val languageA by viewModel.languageA.collectAsState()
    val languageB by viewModel.languageB.collectAsState()
    val turns by viewModel.turns.collectAsState()
    val phase by viewModel.phase.collectAsState()
    val activeSide by viewModel.activeSide.collectAsState()
    val isSpeaking by viewModel.speechPlayer.isSpeaking.collectAsState()
    val level by viewModel.audioLevel.collectAsState()
    val language = if (side == Side.BOTTOM) languageA else languageB
    val active = activeSide == side
    val listening = active && phase == Phase.LISTENING
    val working = active && (phase == Phase.TRANSLATING || phase == Phase.SPEAKING)
    // This person hears the newest translation while it plays.
    val hearing = isSpeaking && turns.lastOrNull()?.let { it.from != side } == true

    val listState = rememberLazyListState()
    LaunchedEffect(turns.size, turns.lastOrNull()?.translation, turns.lastOrNull()?.heard) {
        if (turns.isNotEmpty()) listState.animateScrollToItem(turns.size - 1)
    }

    val busy = phase == Phase.TRANSLATING
    val speakButton: @Composable (Boolean) -> Unit = { compact ->
        SpeakButton(
            compact = compact,
            listening = listening,
            translating = working && busy,
            enabled = !busy,
            level = level,
            tag = "live_translator_speak_${side.name.lowercase()}",
            onClick = { onSpeak(side) },
        )
    }

    BoxWithConstraints(modifier = modifier) {
    // A short half keeps its room for the conversation: the speak button moves into the language row.
    val compact = maxHeight < 300.dp
    Column(modifier = Modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 8.dp)) {
        Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            LanguagePicker(language = language, tag = "live_translator_language_${side.name.lowercase()}") {
                viewModel.setLanguage(side, it)
            }
            Spacer(modifier = Modifier.weight(1f))
            val status = when {
                listening -> R.string.live_translator_listening
                working && phase == Phase.TRANSLATING -> R.string.live_translator_translating
                hearing -> R.string.live_translator_speaking
                else -> null
            }
            if (status != null) {
                Text(
                    text = stringResource(status),
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.primary
                )
            }
            if (compact) speakButton(true)
        }
        if (!language.speaks) {
            Text(
                text = stringResource(R.string.live_translator_text_only, stringResource(language.nameRes)),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }

        LazyColumn(
            state = listState,
            modifier = Modifier.weight(1f).fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            if (turns.isEmpty()) {
                item {
                    Text(
                        text = stringResource(R.string.live_translator_hint),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        textAlign = TextAlign.Center,
                        modifier = Modifier.fillMaxWidth().padding(top = 24.dp)
                    )
                }
            }
            items(turns, key = { it.id }) { turn ->
                if (turn.from == side) {
                    // What this person said, written down.
                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
                        Text(
                            text = turn.heard.ifBlank { if (turn.done) "" else "..." },
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            textAlign = TextAlign.End,
                            modifier = Modifier.widthIn(max = 320.dp)
                        )
                    }
                } else {
                    // What the other person said, in this person's language.
                    Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.Top) {
                        Surface(
                            shape = RoundedCornerShape(16.dp),
                            color = MaterialTheme.colorScheme.primaryContainer,
                            modifier = Modifier.weight(1f, fill = false)
                        ) {
                            Text(
                                text = turn.translation.ifBlank { "..." },
                                style = MaterialTheme.typography.titleLarge,
                                color = MaterialTheme.colorScheme.onPrimaryContainer,
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp).testTag("live_translator_translation")
                            )
                        }
                        if (turn.speech != null && turn.done) {
                            IconButton(onClick = { viewModel.replay(turn) }) {
                                Icon(Icons.AutoMirrored.Filled.VolumeUp, contentDescription = stringResource(R.string.live_translator_replay))
                            }
                        }
                    }
                }
            }
        }

        if (!compact) {
            Column(modifier = Modifier.fillMaxWidth().padding(top = 8.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                speakButton(false)
                Text(
                    text = stringResource(if (listening) R.string.live_translator_stop else R.string.live_translator_tap_to_speak),
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(top = 4.dp)
                )
            }
        }
    }
    }
}

/** A person's speak button; [compact]: the small one in the language row of a short half. */
@Composable
private fun SpeakButton(
    compact: Boolean,
    listening: Boolean,
    translating: Boolean,
    enabled: Boolean,
    level: Float,
    tag: String,
    onClick: () -> Unit,
) {
    val size = if (compact) 44.dp else 72.dp
    val iconSize = if (compact) 22.dp else 32.dp
    Box(contentAlignment = Alignment.Center) {
        if (listening) {
            // The voice's level around the button while listening.
            Box(
                modifier = Modifier
                    .size(size + 4.dp)
                    .scale(1f + level.coerceIn(0f, 1f) * 0.5f)
                    .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.2f), CircleShape)
            )
        }
        FilledIconButton(
            onClick = onClick,
            enabled = enabled,
            modifier = Modifier.size(size).testTag(tag),
            colors = if (listening) IconButtonDefaults.filledIconButtonColors(containerColor = MaterialTheme.colorScheme.error)
                else IconButtonDefaults.filledIconButtonColors()
        ) {
            when {
                translating -> CircularProgressIndicator(modifier = Modifier.size(iconSize - 4.dp), strokeWidth = 3.dp)
                listening -> Icon(Icons.Default.Stop, contentDescription = stringResource(R.string.live_translator_stop), modifier = Modifier.size(iconSize))
                else -> Icon(Icons.Default.Mic, contentDescription = stringResource(R.string.live_translator_tap_to_speak), modifier = Modifier.size(iconSize))
            }
        }
    }
}

@Composable
private fun LanguagePicker(language: LiveTranslatorLanguage, tag: String, onSelected: (LiveTranslatorLanguage) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        TextButton(onClick = { expanded = true }, modifier = Modifier.testTag(tag)) {
            Text(text = stringResource(language.nameRes), style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
            Icon(Icons.Default.ArrowDropDown, contentDescription = null)
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }, modifier = Modifier.heightIn(max = 420.dp)) {
            liveTranslatorLanguages.forEach { option ->
                DropdownMenuItem(
                    text = { Text(stringResource(option.nameRes)) },
                    onClick = {
                        expanded = false
                        onSelected(option)
                    }
                )
            }
        }
    }
}
