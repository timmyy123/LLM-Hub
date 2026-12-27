package com.llmhub.llmhub.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material.icons.outlined.*
import androidx.compose.material3.*
import androidx.compose.ui.graphics.Color
import androidx.compose.runtime.*
import androidx.compose.runtime.snapshots.SnapshotStateList
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.Dp
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.lifecycle.viewmodel.compose.viewModel
import io.ktor.client.HttpClient
import io.ktor.client.engine.android.Android
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.flow.first
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.window.Dialog
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.runtime.rememberCoroutineScope
import android.net.Uri
import com.llmhub.llmhub.embedding.RagServiceManager
import com.llmhub.llmhub.utils.FileUtils
import com.llmhub.llmhub.R
import java.io.File
import com.llmhub.llmhub.BuildConfig
import com.llmhub.llmhub.data.LiteRtTtsModel
import com.llmhub.llmhub.data.PocketTtsModel
import com.llmhub.llmhub.data.SupertonicModel
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.ModelDownloader
import com.llmhub.llmhub.data.ThemeMode
import com.llmhub.llmhub.data.ThemePreferences
import com.llmhub.llmhub.data.localFileName
import com.llmhub.llmhub.viewmodels.ThemeViewModel
import com.llmhub.llmhub.viewmodels.ModelDownloadViewModel
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(
    onNavigateBack: () -> Unit,
    onNavigateToModels: () -> Unit,
    onNavigateToAbout: () -> Unit,
    onNavigateToTerms: () -> Unit,
    onNavigateToPremium: () -> Unit = {},
    onNavigateToStorage: () -> Unit = {},
    themeViewModel: ThemeViewModel = viewModel()
) {
    val uriHandler = LocalUriHandler.current
    val coroutineScope = rememberCoroutineScope()
    var showReembedDialogGlobal by remember { mutableStateOf(false) }
    val context = LocalContext.current
    var showThemeDialog by remember { mutableStateOf(false) }
    var showLanguageDialog by remember { mutableStateOf(false) }
    var showHfTokenDialog by remember { mutableStateOf(false) }
    var customHfToken by remember { mutableStateOf(ModelDownloadViewModel.getCustomToken(context)) }
    val currentThemeMode by themeViewModel.themeMode.collectAsState()
    val ggufPreferences = remember(context) { ThemePreferences(context) }
    val ggufUseVulkan by ggufPreferences.ggufUseVulkan.collectAsState(
        initial = ggufPreferences.defaultGgufUseVulkan(),
    )
    var showLaunchFeatureDialog by remember { mutableStateOf(false) }
    val savedLaunchFeature by ggufPreferences.launchFeature.collectAsState(initial = null)
    val embeddingEnabled by themeViewModel.embeddingEnabled.collectAsState()
    val memoryEnabled by themeViewModel.memoryEnabled.collectAsState()
    val selectedEmbeddingModel by themeViewModel.selectedEmbeddingModel.collectAsState()
    val currentLanguage by themeViewModel.appLanguage.collectAsState()
    val autoReadoutEnabled by themeViewModel.autoReadoutEnabled.collectAsState()
    val isPremium by (context.applicationContext as com.llmhub.llmhub.LlmHubApplication)
        .billingManager.isPremium.collectAsState(initial = false)
    // Null is Home.
    val launchFeature = launchFeatureFor(savedLaunchFeature, isPremium)

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(stringResource(R.string.settings)) },
                navigationIcon = {
                    IconButton(
                        onClick = onNavigateBack,
                        modifier = Modifier.size(48.dp)
                    ) {
                        Icon(
                            Icons.Default.ArrowBack,
                            contentDescription = stringResource(R.string.content_description_back),
                            tint = MaterialTheme.colorScheme.onSurface
                        )
                    }
                }
            )
        }
    ) { paddingValues ->
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues),
            contentPadding = PaddingValues(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            item {
                SettingsSection(title = stringResource(R.string.models)) {
                    SettingsItem(
                        icon = Icons.Default.GetApp,
                        title = stringResource(R.string.download_models),
                        subtitle = stringResource(R.string.browse_download_models),
                        onClick = onNavigateToModels
                    )

                    SettingsItem(
                        icon = Icons.Default.Storage,
                        title = stringResource(R.string.storage_title),
                        subtitle = stringResource(R.string.storage_settings_subtitle),
                        onClick = onNavigateToStorage
                    )

                    var isSyncingModels by remember { mutableStateOf(false) }
                    var syncedModelCount by remember { mutableStateOf<Int?>(null) }
                    SettingsItem(
                        icon = Icons.Default.Sync,
                        title = stringResource(R.string.sync_models_title),
                        subtitle = when {
                            isSyncingModels -> stringResource(R.string.sync_models_running)
                            syncedModelCount != null -> stringResource(R.string.sync_models_result, syncedModelCount!!)
                            else -> stringResource(R.string.sync_models_desc)
                        },
                        onClick = {
                            if (!isSyncingModels) {
                                isSyncingModels = true
                                coroutineScope.launch {
                                    syncedModelCount = com.llmhub.llmhub.data.ModelAvailabilityProvider.syncWithFiles(context)
                                    isSyncingModels = false
                                }
                            }
                        }
                    )

                    SettingsItem(
                        icon = Icons.Default.VpnKey,
                        title = stringResource(R.string.hf_token_title),
                        subtitle = if (customHfToken.isNotBlank()) {
                            stringResource(R.string.hf_token_custom_active)
                        } else {
                            stringResource(R.string.hf_token_using_default)
                        },
                        onClick = { showHfTokenDialog = true }
                    )

                    if (!DeviceInfo.isLlamaCppVulkanBlocked()) Column(modifier = Modifier.fillMaxWidth().padding(vertical = 12.dp)) {
                        Text(stringResource(R.string.gguf_vulkan_setting), style = MaterialTheme.typography.bodyLarge)
                        Spacer(modifier = Modifier.height(8.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth().selectableGroup(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            listOf(false to "OpenCL", true to "Vulkan").forEach { (useVulkan, label) ->
                                val selected = ggufUseVulkan == useVulkan
                                val buttonShape = RoundedCornerShape(12.dp)
                                Surface(
                                    modifier = Modifier
                                        .weight(1f)
                                        .height(48.dp)
                                        .clip(buttonShape)
                                        .selectable(
                                            selected = selected,
                                            role = Role.RadioButton,
                                            onClick = {
                                                coroutineScope.launch { ggufPreferences.setGgufUseVulkan(useVulkan) }
                                            },
                                        ),
                                    shape = buttonShape,
                                    color = if (selected) MaterialTheme.colorScheme.primaryContainer
                                        else MaterialTheme.colorScheme.surface,
                                    border = BorderStroke(
                                        1.dp,
                                        if (selected) MaterialTheme.colorScheme.primary
                                            else MaterialTheme.colorScheme.outlineVariant,
                                    ),
                                ) {
                                    Box(contentAlignment = Alignment.Center) {
                                        Text(
                                            label,
                                            color = if (selected) MaterialTheme.colorScheme.onPrimaryContainer
                                                else MaterialTheme.colorScheme.onSurface,
                                        )
                                    }
                                }
                            }
                        }
                    }

                    // Embedding Model Selection
                    EmbeddingModelSelector(themeViewModel = themeViewModel)

                    // TTS Model Selection
                    TtsModelSelector(themeViewModel = themeViewModel)

                    // Speech recognizer for AI Chat's mic
                    DictationModelSelector(themeViewModel = themeViewModel)

                    // TTS Voice Selection
                    TtsVoiceSelector(themeViewModel = themeViewModel)

                    // TTS Device Selection
                    TtsDeviceSelector(themeViewModel = themeViewModel)
                }
            }

            item {
                SettingsSection(title = stringResource(R.string.features)) {
                    // Memory (global context) toggle (Premium feature)
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            Icons.Default.Storage,
                            contentDescription = null,
                            tint = if (isPremium) MaterialTheme.colorScheme.onSurfaceVariant
                                   else MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.5f),
                            modifier = Modifier.size(24.dp)
                        )

                        Spacer(modifier = Modifier.width(16.dp))

                        Column(
                            modifier = Modifier.weight(1f)
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(
                                    text = stringResource(R.string.memory),
                                    style = MaterialTheme.typography.bodyLarge,
                                    color = if (isPremium) MaterialTheme.colorScheme.onSurface
                                            else MaterialTheme.colorScheme.onSurface.copy(alpha = 0.5f)
                                )
                                if (!isPremium) {
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Icon(
                                        Icons.Default.Lock,
                                        contentDescription = null,
                                        modifier = Modifier.size(14.dp),
                                        tint = Color(0xFFFFD700)
                                    )
                                }
                            }
                            Text(
                                text = if (!isPremium) stringResource(R.string.premium_tap_to_unlock)
                                       else if (memoryEnabled) stringResource(R.string.memory_description_enabled)
                                       else stringResource(R.string.memory_requires_rag),
                                style = MaterialTheme.typography.bodyMedium,
                                color = if (isPremium) MaterialTheme.colorScheme.onSurfaceVariant
                                        else MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.5f)
                            )
                        }

                        if (isPremium) {
                            Switch(
                                checked = memoryEnabled,
                                onCheckedChange = { enabled ->
                                    // Only allow enabling if embeddings/RAG are enabled AND an embedding model is selected
                                    if (enabled && (!embeddingEnabled || selectedEmbeddingModel.isNullOrBlank())) {
                                        // Ignore — UI indicates why toggle is disabled
                                        return@Switch
                                    }
                                    themeViewModel.setMemoryEnabled(enabled)

                                    if (enabled) {
                                        // If user re-enables memory after changing embedding model, show re-embedding
                                        coroutineScope.launch {
                                            try {
                                                val prefs = com.llmhub.llmhub.data.ThemePreferences(context)
                                                val embeddingsOn = prefs.embeddingEnabled.first()
                                                val currentModel = prefs.selectedEmbeddingModel.first()
                                                if (!embeddingsOn || currentModel.isNullOrBlank()) return@launch

                                                val db = com.llmhub.llmhub.data.LlmHubDatabase.getDatabase(context)
                                                val hasAnyMemory = withContext(kotlinx.coroutines.Dispatchers.IO) {
                                                    db.memoryDao().getAllMemory().first().isNotEmpty()
                                                }
                                                if (!hasAnyMemory) return@launch

                                                val needsReembed = withContext(kotlinx.coroutines.Dispatchers.IO) {
                                                    val chunks = db.memoryDao().getAllChunks()
                                                    // No chunks (docs exist but not embedded) or any chunk model differs
                                                    chunks.isEmpty() || chunks.any { it.embeddingModel != currentModel }
                                                }
                                                if (!needsReembed) return@launch

                                                showReembedDialogGlobal = true

                                                withContext(kotlinx.coroutines.Dispatchers.IO) {
                                                    val ragManager = com.llmhub.llmhub.embedding.RagServiceManager.getInstance(context)
                                                    try {
                                                        ragManager.clearGlobalDocuments()
                                                        val docs = db.memoryDao().getAllMemory().first()
                                                        docs.forEach { doc ->
                                                            try { db.memoryDao().update(doc.copy(status = "PENDING", chunkCount = 0)) } catch (_: Exception) { }
                                                        }
                                                        try { db.memoryDao().deleteAllChunks() } catch (_: Exception) { }

                                                        val processor = com.llmhub.llmhub.data.MemoryProcessor(context, db)
                                                        processor.processPending()

                                                        try { withTimeoutOrNull(5_000) { com.llmhub.llmhub.data.MemoryProcessor.processing.first { it } } } catch (_: Exception) { }
                                                        com.llmhub.llmhub.data.MemoryProcessor.processing.first { running -> !running }
                                                    } catch (e: Exception) {
                                                        android.util.Log.w("SettingsScreen", "Re-embedding after memory enable failed: ${e.message}")
                                                    } finally {
                                                        withContext(kotlinx.coroutines.Dispatchers.Main) {
                                                            showReembedDialogGlobal = false
                                                            android.widget.Toast.makeText(context, context.getString(com.llmhub.llmhub.R.string.reembedding_memory_done), android.widget.Toast.LENGTH_SHORT).show()
                                                        }
                                                    }
                                                }
                                            } catch (e: Exception) {
                                                android.util.Log.w("SettingsScreen", "Failed to check/trigger re-embedding on memory enable: ${e.message}")
                                            }
                                        }
                                    }
                                },
                                enabled = embeddingEnabled && !selectedEmbeddingModel.isNullOrBlank()
                            )
                        } else {
                            TextButton(onClick = onNavigateToPremium) {
                                Text(
                                    stringResource(R.string.premium_go_premium),
                                    color = Color(0xFFFFD700)
                                )
                            }
                        }
                    }

                    // Auto Readout toggle (Premium feature)
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            Icons.Default.VolumeUp,
                            contentDescription = null,
                            tint = if (isPremium) MaterialTheme.colorScheme.onSurfaceVariant
                                   else MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.5f),
                            modifier = Modifier.size(24.dp)
                        )

                        Spacer(modifier = Modifier.width(16.dp))

                        Column(
                            modifier = Modifier.weight(1f)
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(
                                    text = stringResource(R.string.auto_readout),
                                    style = MaterialTheme.typography.bodyLarge,
                                    color = if (isPremium) MaterialTheme.colorScheme.onSurface
                                            else MaterialTheme.colorScheme.onSurface.copy(alpha = 0.5f)
                                )
                                if (!isPremium) {
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Icon(
                                        Icons.Default.Lock,
                                        contentDescription = null,
                                        modifier = Modifier.size(14.dp),
                                        tint = Color(0xFFFFD700)
                                    )
                                }
                            }
                            Text(
                                text = if (isPremium)
                                    stringResource(R.string.auto_readout_description)
                                else
                                    stringResource(R.string.premium_tap_to_unlock),
                                style = MaterialTheme.typography.bodyMedium,
                                color = if (isPremium) MaterialTheme.colorScheme.onSurfaceVariant
                                        else MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.5f)
                            )
                        }

                        if (isPremium) {
                            Switch(
                                checked = autoReadoutEnabled,
                                onCheckedChange = { enabled ->
                                    themeViewModel.setAutoReadoutEnabled(enabled)
                                }
                            )
                        } else {
                            TextButton(onClick = onNavigateToPremium) {
                                Text(
                                    stringResource(R.string.premium_go_premium),
                                    color = Color(0xFFFFD700)
                                )
                            }
                        }
                    }

                    // RAG matching thresholds (memory and documents in chats): one slider per value, per embedding model
                    if (embeddingEnabled && !selectedEmbeddingModel.isNullOrBlank()) {
                        val thresholdContext = LocalContext.current
                        val isGemmaEmbedding = com.llmhub.llmhub.embedding.RagMatchThreshold.isEmbeddingGemma(selectedEmbeddingModel)
                        val thresholdParams = com.llmhub.llmhub.embedding.RagMatchThreshold.paramsFor(isGemmaEmbedding)
                        var thresholdValues by remember(isGemmaEmbedding) {
                            mutableStateOf(thresholdParams.associateWith {
                                com.llmhub.llmhub.embedding.RagMatchThreshold.get(thresholdContext, it).toFloat()
                            })
                        }
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 16.dp, vertical = 12.dp)
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Icon(
                                    Icons.Default.Tune,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                    modifier = Modifier.size(24.dp)
                                )
                                Spacer(modifier = Modifier.width(16.dp))
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(
                                        text = stringResource(R.string.rag_threshold_title),
                                        style = MaterialTheme.typography.bodyLarge,
                                        color = MaterialTheme.colorScheme.onSurface
                                    )
                                    Text(
                                        text = stringResource(R.string.rag_threshold_subtitle),
                                        style = MaterialTheme.typography.bodyMedium,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant
                                    )
                                }
                            }
                            thresholdParams.forEach { param ->
                                val isOverlap = param.kind == com.llmhub.llmhub.embedding.RagMatchThreshold.Kind.OVERLAP
                                val label = stringResource(
                                    when (param) {
                                        com.llmhub.llmhub.embedding.RagMatchThreshold.Param.GEMMA_SIMILARITY -> R.string.rag_threshold_similarity_alone
                                        com.llmhub.llmhub.embedding.RagMatchThreshold.Param.GEMMA_SIMILARITY_WITH_OVERLAP,
                                        com.llmhub.llmhub.embedding.RagMatchThreshold.Param.GECKO_SIMILARITY_WITH_OVERLAP -> R.string.rag_threshold_similarity_with_overlap
                                        com.llmhub.llmhub.embedding.RagMatchThreshold.Param.GEMMA_OVERLAP,
                                        com.llmhub.llmhub.embedding.RagMatchThreshold.Param.GECKO_OVERLAP -> R.string.rag_threshold_overlap
                                        com.llmhub.llmhub.embedding.RagMatchThreshold.Param.GECKO_HIGH_SIMILARITY -> R.string.rag_threshold_high_similarity
                                        com.llmhub.llmhub.embedding.RagMatchThreshold.Param.GECKO_HIGH_OVERLAP -> R.string.rag_threshold_high_overlap
                                    }
                                )
                                val value = thresholdValues[param] ?: param.default.toFloat()
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(start = 40.dp, top = 8.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Text(
                                        text = label,
                                        style = MaterialTheme.typography.bodyMedium,
                                        color = MaterialTheme.colorScheme.onSurface,
                                        modifier = Modifier.weight(1f)
                                    )
                                    Text(
                                        text = String.format(java.util.Locale.US, if (isOverlap) "%.3f" else "%.2f", value),
                                        style = MaterialTheme.typography.titleSmall,
                                        color = MaterialTheme.colorScheme.onSurface
                                    )
                                }
                                Slider(
                                    value = value,
                                    onValueChange = {
                                        val step = if (isOverlap) 1000f else 100f
                                        thresholdValues = thresholdValues + (param to kotlin.math.round(it * step) / step)
                                    },
                                    onValueChangeFinished = {
                                        com.llmhub.llmhub.embedding.RagMatchThreshold.set(thresholdContext, param, thresholdValues[param] ?: value)
                                    },
                                    valueRange = param.min..param.max,
                                    modifier = Modifier.padding(start = 40.dp)
                                )
                            }
                            // Always shown so the defaults can be restored at any time
                            TextButton(
                                onClick = {
                                    com.llmhub.llmhub.embedding.RagMatchThreshold.reset(thresholdContext, isGemmaEmbedding)
                                    thresholdValues = thresholdParams.associateWith { it.default.toFloat() }
                                },
                                modifier = Modifier.padding(start = 28.dp)
                            ) {
                                Text(stringResource(R.string.rag_threshold_reset))
                            }
                        }
                    }

                    // Memory manager: allow paste/upload when memory is enabled
                    var showMemoryDialog by remember { mutableStateOf(false) }
                    if (memoryEnabled) {
                        SettingsItem(
                            icon = Icons.Default.UploadFile,
                            title = stringResource(R.string.manage_memory),
                            subtitle = stringResource(R.string.manage_memory_subtitle),
                            onClick = { showMemoryDialog = true }
                        )
                        if (showMemoryDialog) {
                            val context = LocalContext.current
                            // capture keyboard controller in composable scope so coroutine code can call hide()
                            val keyboardController = LocalSoftwareKeyboardController.current
                            val ragServiceManager = com.llmhub.llmhub.embedding.RagServiceManager.getInstance(context)
                            val coroutineScope = rememberCoroutineScope()
                            var pasteText by remember { mutableStateOf(TextFieldValue("")) }
                            // Normalize old localized metadata values to tokens (uploaded/pasted) so rendering is locale-aware.
                            LaunchedEffect(Unit) {
                                val db = com.llmhub.llmhub.data.LlmHubDatabase.getDatabase(context)
                                val list = db.memoryDao().getAllMemory().first()
                                list.forEach { doc ->
                                    val lower = doc.metadata.lowercase()
                                    when {
                                        // direct resource matches (already localized for this locale)
                                        doc.metadata == context.getString(R.string.global_memory_uploaded_by) || lower == context.getString(R.string.global_memory_uploaded_by).lowercase() -> {
                                            db.memoryDao().update(doc.copy(metadata = "uploaded"))
                                        }
                                        doc.metadata == context.getString(R.string.global_memory_pasted_by) || lower == context.getString(R.string.global_memory_pasted_by).lowercase() -> {
                                            db.memoryDao().update(doc.copy(metadata = "pasted"))
                                        }
                                        // English / other-language heuristics: look for common substrings used in translations
                                        lower.contains("uploaded") || lower.contains("uploaded to") || lower.contains("file saved") || lower.contains("subido") || lower.contains("enviado") || lower.contains("télévers") || lower.contains("enregistr") || lower.contains("hochgeladen") || lower.contains("загруз") -> {
                                            db.memoryDao().update(doc.copy(metadata = "uploaded"))
                                        }
                                        lower.contains("pasted") || lower.contains("pegad") || lower.contains("colad") || lower.contains("coll") || lower.contains("eingef") || lower.contains("встав") -> {
                                            db.memoryDao().update(doc.copy(metadata = "pasted"))
                                        }
                                        // otherwise leave as-is (could be custom text)
                                    }
                                }
                            }
                            // State to hold picked file info for preview-before-insert
                            var pickedFileInfo by remember { mutableStateOf<FileUtils.FileInfo?>(null) }
                            var showPickedFilePreview by remember { mutableStateOf(false) }

                            val documentPickerLauncher = rememberLauncherForActivityResult(
                                contract = ActivityResultContracts.GetContent()
                            ) { uri: Uri? ->
                                uri?.let { selectedUri ->
                                    coroutineScope.launch {
                                        val info = FileUtils.getFileInfo(context, selectedUri)
                                        if (info == null) {
                                            android.widget.Toast.makeText(context, context.getString(R.string.memory_upload_failed), android.widget.Toast.LENGTH_SHORT).show()
                                            return@launch
                                        }
                                        // Save file info and show preview dialog; actual insertion happens when user confirms
                                        pickedFileInfo = info.copy(uri = selectedUri)
                                        showPickedFilePreview = true
                                    }
                                }
                            }

                            // Show file preview dialog when a file was picked
                            if (showPickedFilePreview && pickedFileInfo != null) {
                                com.llmhub.llmhub.components.FilePreviewDialog(
                                    fileInfo = pickedFileInfo!!,
                                    onDismiss = {
                                        showPickedFilePreview = false
                                        pickedFileInfo = null
                                    },
                                    onRemove = null,
                                    confirmAction = {
                                        // Insert the picked file into memory and process embeddings
                                        coroutineScope.launch {
                                            try {
                                                val db = com.llmhub.llmhub.data.LlmHubDatabase.getDatabase(context)
                                                val info = pickedFileInfo!!

                                                // Check if file type is supported for memory
                                                if (!FileUtils.isFileTypeSupportedForMemory(info.type)) {
                                                    android.widget.Toast.makeText(context, context.getString(R.string.memory_upload_unsupported_type), android.widget.Toast.LENGTH_SHORT).show()
                                                    return@launch
                                                }

                                                val content = FileUtils.extractTextContent(context, info.uri, info.type)
                                                if (content != null) {
                                                    val id = "mem_${System.currentTimeMillis()}"
                                                    val doc = com.llmhub.llmhub.data.MemoryDocument(
                                                        id = id,
                                                        fileName = info.name,
                                                        content = content,
                                                        metadata = "uploaded",
                                                        createdAt = System.currentTimeMillis(),
                                                        status = "PENDING",
                                                        chunkCount = 0
                                                    )
                                                    db.memoryDao().insert(doc)
                                                    val processor = com.llmhub.llmhub.data.MemoryProcessor(context, db)
                                                    processor.processPending()
                                                    keyboardController?.hide()
                                                    android.widget.Toast.makeText(context, context.getString(R.string.memory_upload_success), android.widget.Toast.LENGTH_SHORT).show()
                                                } else {
                                                    android.widget.Toast.makeText(context, context.getString(R.string.memory_upload_failed), android.widget.Toast.LENGTH_SHORT).show()
                                                }
                                            } catch (e: Exception) {
                                                android.util.Log.w("SettingsScreen", "Failed inserting uploaded memory: ${e.message}")
                                                android.widget.Toast.makeText(context, context.getString(R.string.memory_upload_failed), android.widget.Toast.LENGTH_SHORT).show()
                                            } finally {
                                                // close preview
                                                showPickedFilePreview = false
                                                pickedFileInfo = null
                                            }
                                        }
                                    },
                                    confirmText = context.getString(R.string.save_to_memory)
                                )
                            }


                            // collect saved memories from DB (used below for list + processing state)
                            val memoryFlow = remember { com.llmhub.llmhub.data.LlmHubDatabase.getDatabase(context).memoryDao().getAllMemory() }
                            val memoryList by memoryFlow.collectAsState(initial = emptyList())

                            // Use a Dialog with a Surface so we can fully control sizing and make
                            // the list scroll when vertical space is constrained (landscape/tablet)
                            val configuration = LocalConfiguration.current
                            val screenHeightDp = configuration.screenHeightDp.dp
                            val isLandscape = configuration.screenWidthDp > configuration.screenHeightDp
                            val dialogMaxHeight = if (isLandscape) {
                                (screenHeightDp * 0.75f).coerceAtMost(500.dp)
                            } else {
                                if (screenHeightDp * 0.8f > 640.dp) 640.dp else screenHeightDp * 0.8f
                            }

                            Dialog(onDismissRequest = { showMemoryDialog = false }) {
                                Surface(
                                    shape = MaterialTheme.shapes.large,
                                    tonalElevation = 8.dp,
                                    color = MaterialTheme.colorScheme.surfaceContainer,
                                    modifier = Modifier
                                        .fillMaxWidth(0.92f)
                                        .heightIn(max = dialogMaxHeight)
                                ) {
                                    Column(
                                                modifier = Modifier
                                                    .padding(16.dp)
                                                    // Always allow vertical scrolling when space is constrained.
                                                    .verticalScroll(rememberScrollState())
                                            ) {
                                        Text(stringResource(R.string.manage_memory), style = MaterialTheme.typography.headlineSmall)
                                        Spacer(modifier = Modifier.height(8.dp))
                                        Text(stringResource(R.string.paste_or_upload_to_memory))
                                        Spacer(modifier = Modifier.height(8.dp))
                                        OutlinedTextField(
                                            value = pasteText,
                                            onValueChange = { pasteText = it },
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .height(120.dp),
                                            placeholder = { Text(stringResource(R.string.paste_memory_placeholder)) }
                                        )
                                        Spacer(modifier = Modifier.height(8.dp))

                                        // Buttons: Upload / Save
                                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                                            val buttonShape = MaterialTheme.shapes.large
                                            val buttonModifier = Modifier
                                                .weight(1f)
                                                .height(48.dp)

                                            Button(
                                                onClick = {
                                                    coroutineScope.launch {
                                                        documentPickerLauncher.launch("*/*")
                                                    }
                                                },
                                                modifier = buttonModifier,
                                                enabled = embeddingEnabled && !selectedEmbeddingModel.isNullOrBlank(),
                                                shape = buttonShape
                                            ) {
                                                Text(stringResource(R.string.upload_file))
                                            }

                                            Spacer(modifier = Modifier.width(8.dp))

                                            Button(
                                                onClick = {
                                                    if (pasteText.text.isNotBlank()) {
                                                        coroutineScope.launch {
                                                            val db = com.llmhub.llmhub.data.LlmHubDatabase.getDatabase(context)
                                                            val id = "mem_${System.currentTimeMillis()}"
                                                            val doc = com.llmhub.llmhub.data.MemoryDocument(
                                                                id = id,
                                                                fileName = "pasted_memory_${System.currentTimeMillis()}.txt",
                                                                content = pasteText.text,
                                                                metadata = "pasted",
                                                                createdAt = System.currentTimeMillis(),
                                                                status = "PENDING",
                                                                chunkCount = 0
                                                            )
                                                            db.memoryDao().insert(doc)
                                                            val processor = com.llmhub.llmhub.data.MemoryProcessor(context, db)
                                                            processor.processPending()
                                                            pasteText = TextFieldValue("")
                                                            keyboardController?.hide()
                                                            android.widget.Toast.makeText(context, context.getString(R.string.memory_save_success), android.widget.Toast.LENGTH_SHORT).show()
                                                        }
                                                    } else {
                                                        android.widget.Toast.makeText(context, context.getString(R.string.paste_memory_placeholder), android.widget.Toast.LENGTH_SHORT).show()
                                                    }
                                                },
                                                modifier = buttonModifier,
                                                enabled = embeddingEnabled && !selectedEmbeddingModel.isNullOrBlank(),
                                                shape = buttonShape
                                            ) {
                                                Text(stringResource(R.string.save_to_memory))
                                            }
                                        }

                                        Spacer(modifier = Modifier.height(8.dp))

                                        // Import Chat History button
                                        var showChatImportDialog by remember { mutableStateOf(false) }
                                        Button(
                                            onClick = { showChatImportDialog = true },
                                            modifier = Modifier.fillMaxWidth().height(48.dp),
                                            enabled = embeddingEnabled && !selectedEmbeddingModel.isNullOrBlank(),
                                            shape = MaterialTheme.shapes.large
                                        ) {
                                            Text(stringResource(R.string.import_chat_history))
                                        }

                                        // Chat Import Dialog
                                        if (showChatImportDialog) {
                                            ChatImportDialog(
                                                onDismiss = { showChatImportDialog = false },
                                                onImport = { selectedChats ->
                                                    coroutineScope.launch {
                                                        val db = com.llmhub.llmhub.data.LlmHubDatabase.getDatabase(context)
                                                        selectedChats.forEach { chat ->
                                                            val messages = db.messageDao().getMessagesForChatSync(chat.id)
                                                            val chatText = messages.joinToString("\n\n") { msg ->
                                                                val role = if (msg.isFromUser) "User" else "Assistant"
                                                                "$role: ${msg.content}"
                                                            }

                                                            if (chatText.isNotBlank()) {
                                                                val id = "mem_chat_${chat.id}_${System.currentTimeMillis()}"
                                                                val doc = com.llmhub.llmhub.data.MemoryDocument(
                                                                    id = id,
                                                                    fileName = "Chat: ${chat.title}",
                                                                    content = chatText,
                                                                    metadata = "chat_import",
                                                                    createdAt = System.currentTimeMillis(),
                                                                    status = "PENDING",
                                                                    chunkCount = 0
                                                                )
                                                                db.memoryDao().insert(doc)
                                                            }
                                                        }
                                                        val processor = com.llmhub.llmhub.data.MemoryProcessor(context, db)
                                                        processor.processPending()
                                                        android.widget.Toast.makeText(
                                                            context,
                                                            context.getString(R.string.chat_imported_to_memory),
                                                            android.widget.Toast.LENGTH_SHORT
                                                        ).show()
                                                        showChatImportDialog = false
                                                    }
                                                }
                                            )
                                        }

                                        Spacer(modifier = Modifier.height(12.dp))

                                        // processing indicator
                                        val processorRunning = remember { com.llmhub.llmhub.data.MemoryProcessor.processing }
                                        val processorRunningState by processorRunning.collectAsState(initial = false)
                                        val hasPendingDocs = memoryList.any { it.status == "PENDING" || it.status == "EMBEDDING_IN_PROGRESS" }
                                        // A document left unprocessed by an earlier session (app closed, model failed) has nobody
                                        // working on it: start the processor, so the spinner below always means real work.
                                        val hasUnprocessedDocs = hasPendingDocs || memoryList.any { it.status == "FAILED" }
                                        LaunchedEffect(hasUnprocessedDocs) {
                                            if (hasUnprocessedDocs && !com.llmhub.llmhub.data.MemoryProcessor.processing.value) {
                                                com.llmhub.llmhub.data.MemoryProcessor(
                                                    context, com.llmhub.llmhub.data.LlmHubDatabase.getDatabase(context)
                                                ).processPending()
                                            }
                                        }
                                        if (processorRunningState || hasPendingDocs) {
                                            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(vertical = 8.dp)) {
                                                CircularProgressIndicator(modifier = Modifier.size(20.dp))
                                                Spacer(modifier = Modifier.width(8.dp))
                                                Text(stringResource(R.string.memory_processing), style = MaterialTheme.typography.bodySmall)
                                            }
                                        }
                                        // A document the embedding model could not process: say why instead of spinning.
                                        val memoryFailure by com.llmhub.llmhub.data.MemoryProcessor.failure.collectAsState()
                                        if (!processorRunningState && memoryFailure != null && memoryList.any { it.status == "FAILED" }) {
                                            Text(
                                                stringResource(
                                                    if (memoryFailure == com.llmhub.llmhub.data.MemoryProcessor.Failure.NPU_UNAVAILABLE) R.string.media_search_npu_unavailable
                                                    else R.string.memory_upload_failed
                                                ),
                                                style = MaterialTheme.typography.bodySmall,
                                                color = MaterialTheme.colorScheme.error,
                                                modifier = Modifier.padding(vertical = 8.dp)
                                            )
                                        }

                                        Spacer(modifier = Modifier.height(8.dp))

                                        Text(stringResource(R.string.saved_memories), style = MaterialTheme.typography.titleSmall)
                                        Spacer(modifier = Modifier.height(8.dp))

                                        if (memoryList.isEmpty()) {
                                            Text(stringResource(R.string.no_memories), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                                        } else {
                                            // Clear All button
                                            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
                                                TextButton(onClick = {
                                                    coroutineScope.launch {
                                                        val db = com.llmhub.llmhub.data.LlmHubDatabase.getDatabase(context)
                                                        val ragManager = RagServiceManager.getInstance(context)
                                                        try {
                                                            db.memoryDao().deleteAll()
                                                            db.memoryDao().deleteAllChunks()
                                                            ragManager.clearGlobalDocuments()
                                                            android.widget.Toast.makeText(context, context.getString(R.string.memory_cleared), android.widget.Toast.LENGTH_SHORT).show()
                                                        } catch (e: Exception) {
                                                            android.util.Log.w("SettingsScreen", "Failed to clear memories: ${e.message}")
                                                        }
                                                    }
                                                }) {
                                                    Text(stringResource(R.string.clear_all))
                                                }
                                            }

                                            // Memory items list: allow it to size naturally inside the
                                            // dialog's scrollable column so the entire dialog can scroll
                                            // on small heights (e.g., landscape). Use a max height
                                            // to keep the list usable.
                                            LazyColumn(
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .heightIn(max = 220.dp),
                                                verticalArrangement = Arrangement.spacedBy(6.dp)
                                            ) {
                                                items(memoryList) { mem ->
                                                    var showEditDialog by remember { mutableStateOf(false) }

                                                    Row(
                                                        verticalAlignment = Alignment.CenterVertically,
                                                        modifier = Modifier
                                                            .fillMaxWidth()
                                                            .padding(vertical = 6.dp)
                                                    ) {
                                                        Column(modifier = Modifier.weight(1f)) {
                                                            val displayTitle = if (mem.metadata == "pasted") {
                                                                mem.content.trim().replace("\n", " ").take(120)
                                                            } else mem.fileName
                                                            Text(displayTitle, style = MaterialTheme.typography.bodyMedium)
                                                            val metaLabel = when (mem.metadata) {
                                                                "uploaded" -> context.getString(R.string.global_memory_uploaded_by)
                                                                "pasted" -> context.getString(R.string.global_memory_pasted_by)
                                                                "chat_import" -> context.getString(R.string.chat_imported_to_memory)
                                                                else -> mem.metadata
                                                            }
                                                            Text(metaLabel + " • " + android.text.format.DateFormat.getDateFormat(context).format(mem.createdAt), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                                                        }

                                                        // Edit button (only for pasted memories)
                                                        if (mem.metadata == "pasted") {
                                                            IconButton(onClick = { showEditDialog = true }) {
                                                                Icon(Icons.Default.Edit, contentDescription = "Edit")
                                                            }
                                                        }

                                                        // Delete button
                                                        IconButton(onClick = {
                                                            coroutineScope.launch {
                                                                val db = com.llmhub.llmhub.data.LlmHubDatabase.getDatabase(context)
                                                                val ragManager = RagServiceManager.getInstance(context)
                                                                try {
                                                                    db.memoryDao().delete(mem)
                                                                    db.memoryDao().deleteChunksForDoc(mem.id)
                                                                    ragManager.removeGlobalDocumentChunks(mem.id)
                                                                    val remaining = db.memoryDao().getAllChunks()
                                                                    if (remaining.isNotEmpty()) {
                                                                        ragManager.restoreGlobalDocumentsFromChunks(remaining)
                                                                    }
                                                                } catch (e: Exception) {
                                                                    android.util.Log.w("SettingsScreen", "Failed to delete memory ${mem.id}: ${e.message}")
                                                                }
                                                            }
                                                        }) {
                                                            Icon(Icons.Default.Delete, contentDescription = stringResource(R.string.delete))
                                                        }
                                                    }

                                                    // Edit Dialog
                                                    if (showEditDialog) {
                                                        EditMemoryDialog(
                                                            memory = mem,
                                                            onDismiss = { showEditDialog = false },
                                                            onSave = { updatedContent ->
                                                                coroutineScope.launch {
                                                                    val db = com.llmhub.llmhub.data.LlmHubDatabase.getDatabase(context)
                                                                    val ragManager = RagServiceManager.getInstance(context)
                                                                    try {
                                                                        // Update content
                                                                        val updatedMem = mem.copy(
                                                                            content = updatedContent,
                                                                            status = "PENDING"
                                                                        )
                                                                        db.memoryDao().update(updatedMem)

                                                                        // Delete old chunks and re-embed
                                                                        db.memoryDao().deleteChunksForDoc(mem.id)
                                                                        ragManager.removeGlobalDocumentChunks(mem.id)

                                                                        // Trigger re-embedding
                                                                        val processor = com.llmhub.llmhub.data.MemoryProcessor(context, db)
                                                                        processor.processPending()

                                                                        android.widget.Toast.makeText(
                                                                            context,
                                                                            "Memory updated and re-embedded",
                                                                            android.widget.Toast.LENGTH_SHORT
                                                                        ).show()
                                                                        showEditDialog = false
                                                                    } catch (e: Exception) {
                                                                        android.util.Log.e("SettingsScreen", "Failed to update memory: ${e.message}")
                                                                        android.widget.Toast.makeText(
                                                                            context,
                                                                            "Failed to update memory",
                                                                            android.widget.Toast.LENGTH_SHORT
                                                                        ).show()
                                                                    }
                                                                }
                                                            }
                                                        )
                                                    }
                                                }
                                            }
                                        }

                                        Spacer(modifier = Modifier.height(12.dp))

                                        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
                                            TextButton(onClick = { showMemoryDialog = false }) {
                                                Text(stringResource(R.string.done))
                                            }
                                        }
                                    }
                                }
                            }

                            // (replace-confirmation removed to allow multiple memory entries)
                        }
                    }
                }
            }

            item {
                SettingsSection(title = stringResource(R.string.appearance)) {
                    SettingsItem(
                        icon = Icons.Outlined.Palette,
                        title = stringResource(R.string.theme),
                        subtitle = when (currentThemeMode) {
                            ThemeMode.LIGHT -> stringResource(R.string.theme_light)
                            ThemeMode.DARK -> stringResource(R.string.theme_dark)
                            ThemeMode.SYSTEM -> stringResource(R.string.theme_system)
                        },
                        onClick = {
                            showThemeDialog = true
                        }
                    )

                    SettingsItem(
                        icon = Icons.Default.Language,
                        title = stringResource(R.string.language),
                        subtitle = themeViewModel.getCurrentLanguageDisplayName(),
                        onClick = {
                            showLanguageDialog = true
                        }
                    )

                    SettingsItem(
                        icon = Icons.Default.Launch,
                        title = stringResource(R.string.open_at_launch),
                        subtitle = stringResource(
                            if (isPremium) launchFeature?.title ?: R.string.open_at_launch_home
                            else R.string.premium_tap_to_unlock
                        ),
                        isLocked = !isPremium,
                        onClick = { if (isPremium) showLaunchFeatureDialog = true else onNavigateToPremium() }
                    )
                }
            }

            item {
                SettingsSection(title = stringResource(R.string.information)) {
                    SettingsItem(
                        icon = Icons.Default.Info,
                        title = stringResource(R.string.about),
                        subtitle = stringResource(R.string.app_info_contact),
                        onClick = onNavigateToAbout
                    )

                    SettingsItem(
                        icon = Icons.Default.Description,
                        title = stringResource(R.string.terms_of_service),
                        subtitle = stringResource(R.string.legal_terms_conditions),
                        onClick = onNavigateToTerms
                    )
                }
            }

            item {
                SettingsSection(title = stringResource(R.string.premium_title)) {
                    SettingsItem(
                        icon = Icons.Filled.WorkspacePremium,
                        title = stringResource(if (isPremium) R.string.premium_benefits_title else R.string.premium_go_premium),
                        subtitle = stringResource(if (isPremium) R.string.premium_benefits_subtitle else R.string.premium_tap_to_unlock),
                        onClick = onNavigateToPremium
                    )
                }
            }

            item {
                SettingsSection(title = stringResource(R.string.source_code_section)) {
                    SettingsItem(
                        icon = Icons.Outlined.Code,
                        title = stringResource(R.string.github_repository),
                        subtitle = stringResource(R.string.view_source_contribute),
                        onClick = {
                            uriHandler.openUri("https://github.com/timmyy123/LLM-Hub")
                        }
                    )
                }
            }
        }
    }

    // Hugging Face Token Dialog
    if (showHfTokenDialog) {
        var inputToken by remember { mutableStateOf(customHfToken) }
        var passwordVisible by remember { mutableStateOf(false) }

        AlertDialog(
            onDismissRequest = { showHfTokenDialog = false },
            title = { Text(stringResource(R.string.hf_token_dialog_title)) },
            text = {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Text(
                        text = stringResource(R.string.hf_token_explanation),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )

                    OutlinedTextField(
                        value = inputToken,
                        onValueChange = { inputToken = it },
                        modifier = Modifier.fillMaxWidth(),
                        label = { Text(stringResource(R.string.hf_token_title)) },
                        placeholder = { Text(stringResource(R.string.hf_token_placeholder)) },
                        singleLine = true,
                        visualTransformation = if (passwordVisible) VisualTransformation.None else PasswordVisualTransformation(),
                        trailingIcon = {
                            val image = if (passwordVisible) Icons.Default.Visibility else Icons.Default.VisibilityOff
                            IconButton(onClick = { passwordVisible = !passwordVisible }) {
                                Icon(image, contentDescription = null)
                            }
                        }
                    )

                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        val isCustom = customHfToken.isNotBlank()
                        Icon(
                            imageVector = if (isCustom) Icons.Default.CheckCircle else Icons.Default.Info,
                            contentDescription = null,
                            modifier = Modifier.size(16.dp),
                            tint = if (isCustom) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Text(
                            text = if (isCustom) stringResource(R.string.hf_token_custom_active) else stringResource(R.string.hf_token_using_default),
                            style = MaterialTheme.typography.bodySmall,
                            color = if (isCustom) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }
            },
            confirmButton = {
                Button(
                    onClick = {
                        val clean = inputToken.trim()
                        ModelDownloadViewModel.setCustomToken(context, clean)
                        customHfToken = ModelDownloadViewModel.getCustomToken(context)
                        showHfTokenDialog = false
                    }
                ) {
                    Text(stringResource(R.string.save))
                }
            },
            dismissButton = {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (customHfToken.isNotBlank()) {
                        TextButton(
                            onClick = {
                                ModelDownloadViewModel.setCustomToken(context, null)
                                customHfToken = ""
                                inputToken = ""
                                showHfTokenDialog = false
                            },
                            colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error)
                        ) {
                            Text(stringResource(R.string.hf_token_clear))
                        }
                    }
                    TextButton(onClick = { showHfTokenDialog = false }) {
                        Text(stringResource(R.string.cancel))
                    }
                }
            }
        )
    }

    // Theme Selection Dialog
    if (showThemeDialog) {
        val configuration = LocalConfiguration.current
        val isLandscapeDialog = configuration.screenWidthDp > configuration.screenHeightDp
        AlertDialog(
            onDismissRequest = { showThemeDialog = false },
            title = { Text(stringResource(R.string.choose_theme)) },
            text = {
                // Constrain the height and allow scrolling in landscape
                Column(
                    modifier = Modifier
                        .verticalScroll(rememberScrollState())
                        .heightIn(max = if (isLandscapeDialog) (configuration.screenHeightDp.dp * 0.6f) else Dp.Unspecified)
                ) {
                    val themeOptions = listOf(
                        ThemeMode.LIGHT to stringResource(R.string.theme_light),
                        ThemeMode.DARK to stringResource(R.string.theme_dark),
                        ThemeMode.SYSTEM to stringResource(R.string.theme_system)
                    )
                    themeOptions.forEach { (mode, label) ->
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 4.dp)
                        ) {
                            RadioButton(
                                selected = currentThemeMode == mode,
                                onClick = {
                                    themeViewModel.setThemeMode(mode)
                                    showThemeDialog = false
                                }
                            )

                            Spacer(modifier = Modifier.width(8.dp))

                            Text(
                                text = label,
                                style = MaterialTheme.typography.bodyMedium
                            )
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(
                    onClick = { showThemeDialog = false }
                ) {
                    Text(stringResource(R.string.cancel))
                }
            }
        )
    }

    // Language Selection Dialog
    if (showLanguageDialog) {
        AlertDialog(
            onDismissRequest = { showLanguageDialog = false },
            title = { Text(stringResource(R.string.select_language)) },
            text = {
                Column(
                    modifier = Modifier.verticalScroll(rememberScrollState())
                ) {
                    // System Default option
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 4.dp)
                    ) {
                        RadioButton(
                            selected = currentLanguage == null,
                            onClick = {
                                themeViewModel.setAppLanguage(null)
                                showLanguageDialog = false
                            }
                        )

                        Spacer(modifier = Modifier.width(8.dp))

                        Text(
                            text = stringResource(R.string.system_default),
                            style = MaterialTheme.typography.bodyMedium
                        )
                    }

                    // Language options
                    themeViewModel.getSupportedLanguages().forEach { (code, displayName) ->
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 4.dp)
                        ) {
                            RadioButton(
                                selected = currentLanguage == code,
                                onClick = {
                                    themeViewModel.setAppLanguage(code)
                                    showLanguageDialog = false
                                }
                            )

                            Spacer(modifier = Modifier.width(8.dp))

                            Text(
                                text = displayName,
                                style = MaterialTheme.typography.bodyMedium
                            )
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(
                    onClick = { showLanguageDialog = false }
                ) {
                    Text(stringResource(R.string.cancel))
                }
            }
        )
    }

    // Open at Launch Dialog
    if (showLaunchFeatureDialog) {
        AlertDialog(
            onDismissRequest = { showLaunchFeatureDialog = false },
            title = { Text(stringResource(R.string.open_at_launch)) },
            text = {
                Column(
                    modifier = Modifier
                        .verticalScroll(rememberScrollState())
                        .selectableGroup()
                ) {
                    // Home, then the features in Home's own order.
                    (listOf<FeatureCard?>(null) + HOME_FEATURES).forEach { feature ->
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier
                                .fillMaxWidth()
                                .selectable(selected = launchFeature == feature, role = Role.RadioButton) {
                                    showLaunchFeatureDialog = false
                                    coroutineScope.launch { ggufPreferences.setLaunchFeature(feature?.route) }
                                }
                                .padding(vertical = 12.dp)
                        ) {
                            RadioButton(selected = launchFeature == feature, onClick = null)

                            Spacer(modifier = Modifier.width(12.dp))

                            Text(
                                text = stringResource(feature?.title ?: R.string.open_at_launch_home),
                                style = MaterialTheme.typography.bodyMedium
                            )
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { showLaunchFeatureDialog = false }) {
                    Text(stringResource(R.string.cancel))
                }
            }
        )
    }

    // Global re-embedding modal dialog when triggered by memory re-enable path
    if (showReembedDialogGlobal) {
        Dialog(onDismissRequest = { /* block dismiss while running */ }) {
            Surface(
                shape = MaterialTheme.shapes.large,
                tonalElevation = 8.dp,
                color = MaterialTheme.colorScheme.surfaceContainer,
                modifier = Modifier
                    .fillMaxWidth(0.92f)
                    .wrapContentHeight()
            ) {
                Column(
                    modifier = Modifier.padding(20.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Text(text = stringResource(id = com.llmhub.llmhub.R.string.reembedding_memory_in_progress), style = MaterialTheme.typography.bodyLarge)
                    CircularProgressIndicator()
                }
            }
        }
    }
}

@Composable
private fun SettingsSection(
    title: String,
    content: @Composable ColumnScope.() -> Unit
) {
    Card(
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleMedium,
                color = MaterialTheme.colorScheme.primary,
                modifier = Modifier.padding(bottom = 8.dp)
            )
            content()
        }
    }
}

@Composable
internal fun SettingsItem(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    title: String,
    subtitle: String,
    /** Needs Premium: dimmed, with the lock the Memory row shows. */
    isLocked: Boolean = false,
    onClick: () -> Unit
) {
    val alpha = if (isLocked) 0.5f else 1f
    Card(
        onClick = onClick,
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surface
        )
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                modifier = Modifier.size(24.dp),
                tint = MaterialTheme.colorScheme.onSurface.copy(alpha = alpha)
            )

            Spacer(modifier = Modifier.width(16.dp))

            Column(modifier = Modifier.weight(1f)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        text = title,
                        style = MaterialTheme.typography.bodyLarge,
                        color = MaterialTheme.colorScheme.onSurface.copy(alpha = alpha),
                        modifier = Modifier.weight(1f, fill = false)
                    )
                    if (isLocked) {
                        Spacer(modifier = Modifier.width(6.dp))
                        Icon(
                            Icons.Default.Lock,
                            contentDescription = null,
                            modifier = Modifier.size(14.dp),
                            tint = Color(0xFFFFD700)
                        )
                    }
                }
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = alpha)
                )
            }

            Icon(
                imageVector = Icons.Default.KeyboardArrowRight,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
    }
}

@Composable
private fun EmbeddingModelSelector(themeViewModel: ThemeViewModel) {
    val selectedEmbeddingModel by themeViewModel.selectedEmbeddingModel.collectAsState()
    var showEmbeddingModelDialog by remember { mutableStateOf(false) }
    val context = LocalContext.current
    val coroutineScope = rememberCoroutineScope()
    var showReembedDialog by remember { mutableStateOf(false) }

    // Function to handle embedding model change
    fun handleEmbeddingModelChange(newModel: String?) {
        themeViewModel.setSelectedEmbeddingModel(newModel)
        showEmbeddingModelDialog = false

        // Kick off re-embedding immediately when switching between non-null models and memory is enabled
        coroutineScope.launch {
            try {
                val prefs = com.llmhub.llmhub.data.ThemePreferences(context)
                val embeddingsOn = prefs.embeddingEnabled.first()
                val memoryOn = prefs.memoryEnabled.first()
                if (!embeddingsOn || !memoryOn || newModel.isNullOrBlank()) return@launch

                val db = com.llmhub.llmhub.data.LlmHubDatabase.getDatabase(context)
                val hasAnyMemory = withContext(kotlinx.coroutines.Dispatchers.IO) {
                    db.memoryDao().getAllMemory().first().isNotEmpty()
                }
                if (!hasAnyMemory) return@launch

                showReembedDialog = true

                withContext(kotlinx.coroutines.Dispatchers.IO) {
                    val ragManager = com.llmhub.llmhub.embedding.RagServiceManager.getInstance(context)
                    try {
                        // Clear in-memory global docs
                        ragManager.clearGlobalDocuments()

                        // Mark docs pending and clear chunks
                        val docs = db.memoryDao().getAllMemory().first()
                        docs.forEach { doc ->
                            try { db.memoryDao().update(doc.copy(status = "PENDING", chunkCount = 0)) } catch (_: Exception) { }
                        }
                        try { db.memoryDao().deleteAllChunks() } catch (_: Exception) { }

                        // Start processing
                        val processor = com.llmhub.llmhub.data.MemoryProcessor(context, db)
                        processor.processPending()

                        // Wait until processing starts then completes
                        try {
                            withTimeoutOrNull(5_000) { com.llmhub.llmhub.data.MemoryProcessor.processing.first { it } }
                        } catch (_: Exception) { }
                        com.llmhub.llmhub.data.MemoryProcessor.processing.first { running -> !running }
                    } catch (e: Exception) {
                        android.util.Log.w("SettingsScreen", "Re-embedding from settings failed: ${e.message}")
                    } finally {
                        // Switch back to main for UI updates
                        showReembedDialog = false
                        android.os.Handler(android.os.Looper.getMainLooper()).post {
                            android.widget.Toast.makeText(context, context.getString(com.llmhub.llmhub.R.string.reembedding_memory_done), android.widget.Toast.LENGTH_SHORT).show()
                        }
                    }
                }
            } catch (e: Exception) {
                android.util.Log.w("SettingsScreen", "Failed to trigger re-embedding: ${e.message}")
            }
        }
    }

    // Get downloaded embedding models only
    // From the saved download record (no file checks on the main thread); built once if missing.
    val recordedNames by produceState(initialValue = remember { com.llmhub.llmhub.data.DownloadedModelsRecord.names(context) }) {
        if (value == null) value = com.llmhub.llmhub.data.ModelAvailabilityProvider.downloadedNames(context)
    }
    val downloadedEmbeddingModels = remember(recordedNames) {
        val names = recordedNames.orEmpty()
        com.llmhub.llmhub.data.ModelData.models
            .filter { it.category == "embedding" && it.name in names }
            .map { it.name }
    }

    SettingsItem(
        icon = Icons.Default.Memory,
        title = stringResource(R.string.embedding_model),
        subtitle = selectedEmbeddingModel ?: stringResource(R.string.no_embedding_model_selected),
        onClick = { showEmbeddingModelDialog = true }
    )

    if (showEmbeddingModelDialog) {
        AlertDialog(
            onDismissRequest = { showEmbeddingModelDialog = false },
            title = { Text(stringResource(R.string.select_embedding_model)) },
            text = {
                LazyColumn {
                    items(downloadedEmbeddingModels.size) { index ->
                        val model = downloadedEmbeddingModels[index]
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    handleEmbeddingModelChange(model)
                                }
                                .padding(vertical = 12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            RadioButton(
                                selected = selectedEmbeddingModel == model,
                                onClick = {
                                    handleEmbeddingModelChange(model)
                                }
                            )
                            Spacer(modifier = Modifier.width(12.dp))
                            Text(
                                text = model,
                                style = MaterialTheme.typography.bodyLarge
                            )
                        }
                    }

                    // Option to disable embedding
                    item {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    handleEmbeddingModelChange(null)
                                }
                                .padding(vertical = 12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            RadioButton(
                                selected = selectedEmbeddingModel == null,
                                onClick = {
                                    handleEmbeddingModelChange(null)
                                    showEmbeddingModelDialog = false
                                }
                            )
                            Spacer(modifier = Modifier.width(12.dp))
                            Text(
                                text = stringResource(R.string.disable_embeddings),
                                style = MaterialTheme.typography.bodyLarge
                            )
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { showEmbeddingModelDialog = false }) {
                    Text(stringResource(R.string.cancel))
                }
            }
        )
    }

    // Re-embedding modal dialog (blocking dismiss while running)
    if (showReembedDialog) {
        androidx.compose.ui.window.Dialog(onDismissRequest = { /* block dismiss while running */ }) {
            Surface(
                shape = MaterialTheme.shapes.large,
                tonalElevation = 6.dp,
                color = MaterialTheme.colorScheme.surfaceContainer,
                modifier = Modifier
                    .fillMaxWidth(0.9f)
                    .wrapContentHeight()
            ) {
                Column(
                    modifier = Modifier.padding(20.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Text(text = stringResource(id = com.llmhub.llmhub.R.string.reembedding_memory_in_progress), style = MaterialTheme.typography.bodyLarge)
                    CircularProgressIndicator()
                }
            }
        }
    }
}

@Composable
fun ChatImportDialog(
    onDismiss: () -> Unit,
    onImport: (List<com.llmhub.llmhub.data.ChatEntity>) -> Unit
) {
    val context = androidx.compose.ui.platform.LocalContext.current
    val db = remember { com.llmhub.llmhub.data.LlmHubDatabase.getDatabase(context) }
    val allChats by db.chatDao().getNonEmptyChats().collectAsState(initial = emptyList())
    val selectedChats = remember { mutableStateListOf<com.llmhub.llmhub.data.ChatEntity>() }

    androidx.compose.ui.window.Dialog(onDismissRequest = onDismiss) {
        Surface(
            shape = MaterialTheme.shapes.large,
            tonalElevation = 6.dp,
            color = MaterialTheme.colorScheme.surfaceContainer,
            modifier = Modifier
                .fillMaxWidth(0.9f)
                .fillMaxHeight(0.7f)
        ) {
            Column(
                modifier = Modifier.padding(20.dp)
            ) {
                Text(
                    text = stringResource(R.string.import_chat_history),
                    style = MaterialTheme.typography.headlineSmall
                )
                Spacer(modifier = Modifier.height(8.dp))
                Text(
                    text = stringResource(R.string.select_chats_to_import),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Spacer(modifier = Modifier.height(16.dp))

                // Chat list
                LazyColumn(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    items(allChats) { chat ->
                        val isSelected = selectedChats.contains(chat)
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    if (isSelected) {
                                        selectedChats.remove(chat)
                                    } else {
                                        selectedChats.add(chat)
                                    }
                                }
                                .padding(12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Checkbox(
                                checked = isSelected,
                                onCheckedChange = {
                                    if (it) {
                                        selectedChats.add(chat)
                                    } else {
                                        selectedChats.remove(chat)
                                    }
                                }
                            )
                            Spacer(modifier = Modifier.width(12.dp))
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = chat.title,
                                    style = MaterialTheme.typography.bodyLarge
                                )
                                Text(
                                    text = android.text.format.DateFormat.getDateFormat(context).format(chat.updatedAt),
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    }
                }

                Spacer(modifier = Modifier.height(16.dp))

                // Action buttons
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    TextButton(
                        onClick = onDismiss,
                        modifier = Modifier.weight(1f)
                    ) {
                        Text(stringResource(android.R.string.cancel))
                    }
                    Button(
                        onClick = {
                            if (selectedChats.isNotEmpty()) {
                                onImport(selectedChats.toList())
                            } else {
                                android.widget.Toast.makeText(
                                    context,
                                    context.getString(R.string.no_chats_selected),
                                    android.widget.Toast.LENGTH_SHORT
                                ).show()
                            }
                        },
                        modifier = Modifier.weight(1f),
                        enabled = selectedChats.isNotEmpty()
                    ) {
                        Text(stringResource(R.string.import_selected_chats))
                    }
                }
            }
        }
    }
}

@Composable
fun EditMemoryDialog(
    memory: com.llmhub.llmhub.data.MemoryDocument,
    onDismiss: () -> Unit,
    onSave: (String) -> Unit
) {
    val context = LocalContext.current
    var editedContent by remember { mutableStateOf(memory.content) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(stringResource(R.string.edit_memory)) },
        text = {
            Column {
                OutlinedTextField(
                    value = editedContent,
                    onValueChange = { editedContent = it },
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 200.dp, max = 400.dp),
                    placeholder = { Text(stringResource(R.string.memory_content)) },
                    maxLines = 20
                )
            }
        },
        confirmButton = {
            Button(
                onClick = {
                    if (editedContent.isNotBlank()) {
                        onSave(editedContent.trim())
                    } else {
                        android.widget.Toast.makeText(
                            context,
                            "Memory content cannot be empty",
                            android.widget.Toast.LENGTH_SHORT
                        ).show()
                    }
                },
                enabled = editedContent.isNotBlank()
            ) {
                Text(stringResource(R.string.save_changes))
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text(stringResource(android.R.string.cancel))
            }
        }
    )
}

/**
 * Which ML Kit recognizer AI Chat's mic uses, shown only when more than one is ready (basic and advanced): automatic
 * (the best ready), advanced or basic. Read from what AI Models saved; nothing is asked of the system here.
 */
@Composable
private fun DictationModelSelector(themeViewModel: ThemeViewModel) {
    val context = LocalContext.current
    val options = remember {
        val ready = com.llmhub.llmhub.data.AsrModels.mlKitReadyNames(context)
        listOf(com.llmhub.llmhub.data.AsrModels.MLKIT_ADVANCED_NAME, com.llmhub.llmhub.data.AsrModels.MLKIT_BASIC_NAME)
            .filter { it in ready }
    }
    if (options.size < 2) return
    val selected by themeViewModel.dictationModel.collectAsState()
    var showDialog by remember { mutableStateOf(false) }
    val automatic = stringResource(R.string.dictation_model_automatic)
    val choices = listOf<String?>(null) + options

    SettingsItem(
        icon = Icons.Default.Mic,
        title = stringResource(R.string.dictation_model_setting),
        subtitle = selected ?: automatic,
        onClick = { showDialog = true }
    )

    if (showDialog) {
        AlertDialog(
            onDismissRequest = { showDialog = false },
            title = { Text(stringResource(R.string.dictation_model_setting)) },
            text = {
                LazyColumn {
                    items(choices.size) { index ->
                        val option = choices[index]
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    themeViewModel.setDictationModel(option)
                                    showDialog = false
                                }
                                .padding(vertical = 12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            RadioButton(
                                selected = selected == option,
                                onClick = {
                                    themeViewModel.setDictationModel(option)
                                    showDialog = false
                                }
                            )
                            Spacer(modifier = Modifier.width(12.dp))
                            Text(text = option ?: automatic, style = MaterialTheme.typography.bodyLarge)
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { showDialog = false }) {
                    Text(stringResource(R.string.cancel))
                }
            }
        )
    }
}

@Composable
private fun TtsModelSelector(themeViewModel: ThemeViewModel) {
    val selectedTtsModel by themeViewModel.selectedTtsModel.collectAsState()
    var showTtsModelDialog by remember { mutableStateOf(false) }
    val context = LocalContext.current

    // Downloaded TTS models, from the saved download record (no file checks on the main thread).
    val recordedNames by produceState(initialValue = remember { com.llmhub.llmhub.data.DownloadedModelsRecord.names(context) }) {
        if (value == null) value = com.llmhub.llmhub.data.ModelAvailabilityProvider.downloadedNames(context)
    }
    val downloadedTtsModels = remember(recordedNames) {
        val names = recordedNames.orEmpty()
        com.llmhub.llmhub.data.ModelData.models
            .filter { it.category == "tts" && it.name in names }
            .map { it.name }
    }

    SettingsItem(
        icon = Icons.Default.VolumeUp,
        title = stringResource(R.string.tts_model_setting),
        subtitle = selectedTtsModel ?: stringResource(R.string.system_default_tts),
        onClick = { showTtsModelDialog = true }
    )

    if (showTtsModelDialog) {
        AlertDialog(
            onDismissRequest = { showTtsModelDialog = false },
            title = { Text(stringResource(R.string.tts_model_setting)) },
            text = {
                LazyColumn {
                    // Option for system default TTS
                    item {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    themeViewModel.setSelectedTtsModel(null)
                                    showTtsModelDialog = false
                                }
                                .padding(vertical = 12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            RadioButton(
                                selected = selectedTtsModel == null,
                                onClick = {
                                    themeViewModel.setSelectedTtsModel(null)
                                    showTtsModelDialog = false
                                }
                            )
                            Spacer(modifier = Modifier.width(12.dp))
                            Text(
                                text = stringResource(R.string.system_default_tts),
                                style = MaterialTheme.typography.bodyLarge
                            )
                        }
                    }

                    items(downloadedTtsModels.size) { index ->
                        val model = downloadedTtsModels[index]
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    themeViewModel.setSelectedTtsModel(model)
                                    showTtsModelDialog = false
                                }
                                .padding(vertical = 12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            RadioButton(
                                selected = selectedTtsModel == model,
                                onClick = {
                                    themeViewModel.setSelectedTtsModel(model)
                                    showTtsModelDialog = false
                                }
                            )
                            Spacer(modifier = Modifier.width(12.dp))
                            Text(
                                text = model,
                                style = MaterialTheme.typography.bodyLarge
                            )
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { showTtsModelDialog = false }) {
                    Text(stringResource(R.string.cancel))
                }
            }
        )
    }
}

@Composable
private fun TtsDeviceSelector(themeViewModel: ThemeViewModel) {
    val selectedTtsModel by themeViewModel.selectedTtsModel.collectAsState()
    // Only the LiteRT Kokoro bundle can run on the GPU; ONNX Kokoro, Supertonic and PocketTTS run on the CPU.
    if (!LiteRtTtsModel.isModel(selectedTtsModel) || !LiteRtTtsModel.supportsGpu(selectedTtsModel)) return

    val selectedTtsDevice by themeViewModel.selectedTtsDevice.collectAsState()
    var showTtsDeviceDialog by remember { mutableStateOf(false) }

    val displayDevice = if (selectedTtsDevice.lowercase() == "cpu") "CPU" else "GPU"

    SettingsItem(
        icon = Icons.Default.Memory,
        title = stringResource(R.string.tts_device_setting),
        subtitle = displayDevice,
        onClick = { showTtsDeviceDialog = true }
    )

    if (showTtsDeviceDialog) {
        AlertDialog(
            onDismissRequest = { showTtsDeviceDialog = false },
            title = { Text(stringResource(R.string.tts_device_setting)) },
            text = {
                Column {
                    Row(
                        modifier = Modifier
                             .fillMaxWidth()
                             .clickable {
                                 themeViewModel.setSelectedTtsDevice("gpu")
                                 showTtsDeviceDialog = false
                             }
                             .padding(vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        RadioButton(
                            selected = selectedTtsDevice.lowercase() != "cpu",
                            onClick = {
                                themeViewModel.setSelectedTtsDevice("gpu")
                                showTtsDeviceDialog = false
                            }
                        )
                        Spacer(modifier = Modifier.width(12.dp))
                        Text(
                            text = "GPU",
                            style = MaterialTheme.typography.bodyLarge
                        )
                    }

                    Row(
                        modifier = Modifier
                             .fillMaxWidth()
                             .clickable {
                                 themeViewModel.setSelectedTtsDevice("cpu")
                                 showTtsDeviceDialog = false
                             }
                             .padding(vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        RadioButton(
                            selected = selectedTtsDevice.lowercase() == "cpu",
                            onClick = {
                                themeViewModel.setSelectedTtsDevice("cpu")
                                showTtsDeviceDialog = false
                            }
                        )
                        Spacer(modifier = Modifier.width(12.dp))
                        Text(
                            text = "CPU",
                            style = MaterialTheme.typography.bodyLarge
                        )
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { showTtsDeviceDialog = false }) {
                    Text(stringResource(R.string.cancel))
                }
            }
        )
    }
}

@Composable
private fun TtsVoiceSelector(themeViewModel: ThemeViewModel) {
    val context = LocalContext.current
    val coroutineScope = rememberCoroutineScope()
    val selectedTtsModel by themeViewModel.selectedTtsModel.collectAsState()
    if (selectedTtsModel == null) return
    if (selectedTtsModel == PocketTtsModel.NAME) {
        PocketVoiceSettings()
        return
    }
    if (SupertonicModel.isModel(selectedTtsModel)) {
        SupertonicVoiceSettings()
        return
    }
    selectedTtsModel?.takeIf { LiteRtTtsModel.isModel(it) }?.let {
        LiteRtVoiceSettings(it, themeViewModel)
        return
    }

    val selectedTtsVoice by themeViewModel.selectedTtsVoice.collectAsState()
    var showTtsVoiceDialog by remember { mutableStateOf(false) }
    var downloadingVoiceKey by remember(selectedTtsModel) { mutableStateOf<String?>(null) }
    val downloadedVoiceKeys = remember(selectedTtsModel) { mutableStateMapOf<String, Boolean>() }

    val selectedModel = remember(selectedTtsModel) {
        ModelData.models.find { it.name == selectedTtsModel }
    } ?: return

    val modelDir = remember(selectedTtsModel) {
        File(
            File(context.filesDir, "models"),
            selectedModel.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
        )
    }

    val modelsRoot = remember { File(context.filesDir, "models") }

    fun voiceFileExists(voiceKey: String): Boolean {
        val kokoro = modelsRoot.listFiles { f -> f.isDirectory && f.name.startsWith("Kokoro") }
        return kokoro?.any { File(it, "$voiceKey.bin").exists() } == true
    }

    val voices = listOf(
        // American English Female
        "af" to "American Female (Default)",
        "af_alloy" to "American Female — Alloy",
        "af_aoede" to "American Female — Aoede",
        "af_bella" to "American Female — Bella",
        "af_heart" to "American Female — Heart",
        "af_jessica" to "American Female — Jessica",
        "af_kore" to "American Female — Kore",
        "af_nicole" to "American Female — Nicole",
        "af_nova" to "American Female — Nova",
        "af_river" to "American Female — River",
        "af_sarah" to "American Female — Sarah",
        "af_sky" to "American Female — Sky",
        // American English Male
        "am_adam" to "American Male — Adam",
        "am_echo" to "American Male — Echo",
        "am_eric" to "American Male — Eric",
        "am_fenrir" to "American Male — Fenrir",
        "am_liam" to "American Male — Liam",
        "am_michael" to "American Male — Michael",
        "am_onyx" to "American Male — Onyx",
        "am_puck" to "American Male — Puck",
        "am_santa" to "American Male — Santa",
        // British English Female
        "bf_alice" to "British Female — Alice",
        "bf_emma" to "British Female — Emma",
        "bf_isabella" to "British Female — Isabella",
        "bf_lily" to "British Female — Lily",
        // British English Male
        "bm_daniel" to "British Male — Daniel",
        "bm_fable" to "British Male — Fable",
        "bm_george" to "British Male — George",
        "bm_lewis" to "British Male — Lewis",
        // Spanish
        "ef_dora" to "Spanish Female — Dora",
        "em_alex" to "Spanish Male — Alex",
        "em_santa" to "Spanish Male — Santa",
        // French
        "ff_siwis" to "French Female — Siwis",
        // Hindi
        "hf_alpha" to "Hindi Female — Alpha",
        "hf_beta" to "Hindi Female — Beta",
        "hm_omega" to "Hindi Male — Omega",
        "hm_psi" to "Hindi Male — Psi",
        // Italian
        "if_sara" to "Italian Female — Sara",
        "im_nicola" to "Italian Male — Nicola",
        // Japanese
        "jf_alpha" to "Japanese Female — Alpha",
        "jf_gongitsune" to "Japanese Female — Gongitsune",
        "jf_nezumi" to "Japanese Female — Nezumi",
        "jf_tebukuro" to "Japanese Female — Tebukuro",
        "jm_kumo" to "Japanese Male — Kumo",
        // Portuguese
        "pf_dora" to "Portuguese Female — Dora",
        "pm_alex" to "Portuguese Male — Alex",
        "pm_santa" to "Portuguese Male — Santa",
        // Chinese
        "zf_xiaobei" to "Chinese Female — Xiaobei",
        "zf_xiaoni" to "Chinese Female — Xiaoni",
        "zf_xiaoxiao" to "Chinese Female — Xiaoxiao",
        "zf_xiaoyi" to "Chinese Female — Xiaoyi",
        "zm_yunjian" to "Chinese Male — Yunjian",
        "zm_yunxi" to "Chinese Male — Yunxi",
        "zm_yunxia" to "Chinese Male — Yunxia",
        "zm_yunyang" to "Chinese Male — Yunyang"
    )

    LaunchedEffect(selectedTtsModel) {
        voices.forEach { (voiceKey, _) ->
            downloadedVoiceKeys[voiceKey] = voiceFileExists(voiceKey)
        }
    }

    val anyVoiceDownloaded = downloadedVoiceKeys.values.any { it }
    val currentVoiceName = if (!anyVoiceDownloaded) {
        stringResource(R.string.tts_please_download_voice)
    } else {
        voices.find { it.first == selectedTtsVoice }?.second ?: selectedTtsVoice
    }

    SettingsItem(
        icon = Icons.Default.Face,
        title = stringResource(R.string.tts_voice_setting),
        subtitle = currentVoiceName,
        onClick = { showTtsVoiceDialog = true }
    )

    if (showTtsVoiceDialog) {
        TtsVoiceDownloadDialog(
            voices = voices,
            selectedVoice = selectedTtsVoice,
            downloadedVoices = downloadedVoiceKeys.filterValues { it }.keys,
            downloadingVoice = downloadingVoiceKey,
            onSelect = { voiceKey ->
                themeViewModel.setSelectedTtsVoice(voiceKey)
                showTtsVoiceDialog = false
            },
            onDelete = { voiceKey ->
                val kokoro = modelsRoot.listFiles { f -> f.isDirectory && f.name.startsWith("Kokoro") }
                kokoro?.forEach { dir -> File(dir, "$voiceKey.bin").delete() }
                downloadedVoiceKeys[voiceKey] = false
                if (selectedTtsVoice == voiceKey) {
                    themeViewModel.setSelectedTtsVoice("af_heart")
                }
            },
            onDownload = { voiceKey ->
                downloadingVoiceKey = voiceKey
                coroutineScope.launch {
                    val hfToken = ModelDownloadViewModel.getEffectiveToken(context)
                    val client = HttpClient(Android)
                    try {
                        ModelDownloader(client, context, hfToken)
                            .downloadVoiceFile(selectedModel, voiceKey)
                            .collectLatest { status ->
                                if (status.downloadedBytes > 0) {
                                    downloadedVoiceKeys[voiceKey] = voiceFileExists(voiceKey) ||
                                        (status.totalBytes > 0 && status.downloadedBytes >= status.totalBytes)
                                }
                            }
                        downloadedVoiceKeys[voiceKey] = voiceFileExists(voiceKey)
                        themeViewModel.setSelectedTtsVoice(voiceKey)
                        android.widget.Toast.makeText(
                            context,
                            "${voices.find { it.first == voiceKey }?.second ?: voiceKey} downloaded",
                            android.widget.Toast.LENGTH_SHORT
                        ).show()
                    } catch (e: Exception) {
                        android.widget.Toast.makeText(
                            context,
                            e.message ?: "Voice download failed",
                            android.widget.Toast.LENGTH_SHORT
                        ).show()
                    } finally {
                        client.close()
                        downloadingVoiceKey = null
                    }
                }
            },
            onDismiss = { showTtsVoiceDialog = false }
        )
    }
}
