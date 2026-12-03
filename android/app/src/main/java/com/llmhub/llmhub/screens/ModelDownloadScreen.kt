package com.llmhub.llmhub.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.foundation.text.ClickableText
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import java.io.File
import kotlinx.coroutines.launch
import androidx.activity.ComponentActivity
import android.content.Intent
import android.util.Log
import androidx.lifecycle.ViewModelProvider
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.viewmodels.ModelDownloadViewModel
import androidx.compose.ui.platform.LocalContext
import android.content.Context
import android.app.ActivityManager
import com.llmhub.llmhub.ui.components.*
import androidx.compose.ui.res.stringResource
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.ModelRequirements
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.LlmHubApplication
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import android.net.Uri
import com.llmhub.llmhub.data.localFileName
import com.llmhub.llmhub.data.isVideoGenerationModel
import com.llmhub.llmhub.data.bundleDirectory
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import com.llmhub.llmhub.imagegen.ImageExtrasStore
import com.llmhub.llmhub.imagegen.imageExtraLabel
import java.io.FileInputStream
import java.io.FileOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

import android.view.WindowManager
import androidx.compose.runtime.DisposableEffect

enum class ModelFormat {
    LITERTLM, GGUF, QNN_NPU
}

enum class DownloadCategory {
    MULTIMODAL, TEXT, ASR, TTS, EMBEDDING, IMAGE_GENERATION, IMAGE_UPSCALE, IMAGE_INPAINTING, MUSIC_GENERATION, VIDEO_GENERATION
}

/**
 * Check if GPU is supported for this model
 * Simplified approach - just use the model's supportsGpu flag
 */
private fun isGpuSupportedForModel(model: LLMModel, context: Context): Boolean {
    return model.supportsGpu
}

private fun is8Gen4Device(): Boolean = DeviceInfo.isQualcommNpuSupported()

private fun is8GenFamilyDeviceForQnn(): Boolean {
    return when (DeviceInfo.getChipsetSuffix()) {
        "8gen1", "8gen2", "8gen3", "8gen4", "8gen5", "8gen6" -> true
        else -> false
    }
}

private fun shouldShowNpuBadge(model: LLMModel): Boolean {
    val format = model.modelFormat.lowercase()
    return when (format) {
        // GGUF NPU badge on 888/8gen1/8gen2/8gen3/8gen4/8gen5/7gen4 devices
        "gguf" -> is8Gen4Device()
        // QNN models (listed + imported) on 8 Gen 1/2/3/4-class devices
        "qnn_npu" -> is8GenFamilyDeviceForQnn()
        "litertlm" -> ModelData.isEmbeddingGemma2NpuModel(model)
        // Per-SoC LiteRT Stable Diffusion builds (Google Tensor TPU)
        "litert_npu" -> true
        com.llmhub.llmhub.data.AsrModels.PARAKEET_NPU_FORMAT -> com.llmhub.llmhub.data.AsrModels.isParakeetNpu(model)
        // LTX-Video QNN bundles always run on the Hexagon NPU
        "ltxv_qnn", "ltxv_litert", "sana_litert" -> true
        else -> false
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelDownloadScreen(
    onNavigateBack: () -> Unit = {},
    onNavigateToPremium: () -> Unit = {},
    viewModel: ModelDownloadViewModel? = null,
    initialCategory: DownloadCategory? = null
) {
    val context = LocalContext.current
    val activity = context as ComponentActivity

    // Check premium status
    val isPremium by (context.applicationContext as LlmHubApplication)
        .billingManager.isPremium.collectAsState(initial = false)

    // Use activity-scoped ViewModel to ensure downloads persist across navigation
    val downloadViewModel = viewModel ?: ViewModelProvider(
        activity,
        ViewModelProvider.AndroidViewModelFactory.getInstance(activity.application)
    )[ModelDownloadViewModel::class.java]
    
    val models by downloadViewModel.models.collectAsState()
    val textModels = models.filter { it.category == "text" }
    val multimodalModels = models.filter { it.category == "multimodal" }
    val asrModels = models.filter { it.category == "asr" }
    val ttsModels = models.filter { it.category == "tts" }
    val embeddingModels = models.filter { it.category == "embedding" }
    val imageGenerationModels = models.filter {
        it.category == "image_generation" || it.category == "qnn_npu" || it.category == "mnn_cpu"
    }
    val textGrouped = textModels.groupBy { it.name.substringBefore("(").trim() }
    val multimodalGrouped = multimodalModels.groupBy { it.name.substringBefore("(").trim() }
    val asrGrouped = asrModels.groupBy { it.name.substringBefore("(").trim() }
    val ttsGrouped = ttsModels.groupBy { it.name.substringBefore("(").trim() }
    val embeddingGrouped = embeddingModels.groupBy { it.name.substringBefore("(").trim() }
    val imageGenGrouped = imageGenerationModels.groupBy { it.name.substringBefore("(").trim() }
    val imageUpscaleModels = models.filter { it.category == "image_upscale" }
    val imageUpscaleGrouped = imageUpscaleModels.groupBy { it.name.substringBefore("(").trim() }
    val imageInpaintingModels = models.filter { it.category == com.llmhub.llmhub.data.InpaintModels.CATEGORY }
    val imageInpaintingGrouped = imageInpaintingModels.groupBy { it.name.substringBefore("(").trim() }
    val musicGenModels = models.filter { it.category == "music_generation" }
    val musicGenGrouped = musicGenModels.groupBy { it.name.substringBefore("(").trim() }
    val videoGenModels = models.filter { it.isVideoGenerationModel() }
    val videoGenGrouped = videoGenModels.groupBy { it.name.substringBefore("(").trim() }

    var showImportDialog by remember { mutableStateOf(false) }
    var showStorageDialog by remember { mutableStateOf(false) }
    // The storage choice is offered while an SD card is in, or while models are on one.
    val canChooseStorage = remember { com.llmhub.llmhub.data.ModelStorage.sdCardRoot(context) != null || com.llmhub.llmhub.data.ModelStorage.isOnSdCard(context) }
    var errorDialogInfo by remember { mutableStateOf<Pair<String, String>?>(null) }
    val tabs = listOf(
        DownloadCategory.MULTIMODAL,
        DownloadCategory.TEXT,
        DownloadCategory.ASR,
        DownloadCategory.TTS,
        DownloadCategory.EMBEDDING,
        DownloadCategory.IMAGE_GENERATION,
        DownloadCategory.IMAGE_UPSCALE,
        DownloadCategory.IMAGE_INPAINTING,
        DownloadCategory.MUSIC_GENERATION,
        DownloadCategory.VIDEO_GENERATION
    )
    var selectedTab by remember { mutableStateOf(initialCategory?.let { tabs.indexOf(it) }?.takeIf { it >= 0 } ?: 0) }

    LaunchedEffect(downloadViewModel) {
        downloadViewModel.downloadErrors.collect { errorInfo ->
            errorDialogInfo = errorInfo
        }
    }

    // Keep screen on while any model is downloading or extracting
    val isAnyModelDownloading = models.any { it.isDownloading || it.isExtracting }
    DisposableEffect(isAnyModelDownloading) {
        val window = activity.window
        if (isAnyModelDownloading) {
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        } else {
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
        onDispose {
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { 
                    Text(
                        stringResource(R.string.ai_models),
                        style = MaterialTheme.typography.titleLarge,
                        fontWeight = FontWeight.Bold
                    ) 
                },
                navigationIcon = {
                    IconButton(
                        onClick = onNavigateBack,
                        modifier = Modifier.size(48.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Default.ArrowBack,
                            contentDescription = stringResource(R.string.back),
                            tint = MaterialTheme.colorScheme.onSurface
                        )
                    }
                },
                actions = {
                    if (canChooseStorage) {
                        IconButton(onClick = { showStorageDialog = true }) {
                            Icon(Icons.Default.SdStorage, contentDescription = stringResource(R.string.model_storage_title))
                        }
                    }
                }
            )
        },
        floatingActionButton = {
            FloatingActionButton(
                onClick = {
                    if (isPremium) showImportDialog = true
                    else onNavigateToPremium()
                },
                containerColor = MaterialTheme.colorScheme.primary,
                contentColor = MaterialTheme.colorScheme.onPrimary
            ) {
                Icon(
                    imageVector = if (isPremium) Icons.Default.Add else Icons.Default.Lock,
                    contentDescription = stringResource(R.string.import_external_model)
                )
            }
        },
        containerColor = MaterialTheme.colorScheme.surface
    ) { paddingValues ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
        ) {
            ScrollableTabRow(
                selectedTabIndex = selectedTab,
                edgePadding = 16.dp,
                containerColor = MaterialTheme.colorScheme.surface,
                contentColor = MaterialTheme.colorScheme.primary,
                divider = {
                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))
                }
            ) {
                tabs.forEachIndexed { index, category ->
                    val title = when (category) {
                        DownloadCategory.MULTIMODAL -> stringResource(R.string.vision_models)
                        DownloadCategory.TEXT -> stringResource(R.string.text_models)
                        DownloadCategory.ASR -> stringResource(R.string.asr_models)
                        DownloadCategory.TTS -> stringResource(R.string.tts_models)
                        DownloadCategory.EMBEDDING -> stringResource(R.string.embedding_models)
                        DownloadCategory.IMAGE_GENERATION -> stringResource(R.string.image_generation_models)
                        DownloadCategory.IMAGE_UPSCALE -> stringResource(R.string.image_upscale_models_title)
                        DownloadCategory.IMAGE_INPAINTING -> stringResource(R.string.image_inpainting_models_title)
                        DownloadCategory.MUSIC_GENERATION -> stringResource(R.string.music_generation_models)
                        DownloadCategory.VIDEO_GENERATION -> stringResource(R.string.video_generation_models)
                    }
                    val count = when (category) {
                        DownloadCategory.MULTIMODAL -> multimodalModels.size
                        DownloadCategory.TEXT -> textModels.size
                        DownloadCategory.ASR -> asrModels.size
                        DownloadCategory.TTS -> ttsModels.size
                        DownloadCategory.EMBEDDING -> embeddingModels.size
                        DownloadCategory.IMAGE_GENERATION -> imageGenerationModels.size
                        DownloadCategory.IMAGE_UPSCALE -> imageUpscaleModels.size
                        DownloadCategory.IMAGE_INPAINTING -> imageInpaintingModels.size
                        DownloadCategory.MUSIC_GENERATION -> musicGenModels.size
                        DownloadCategory.VIDEO_GENERATION -> videoGenModels.size
                    }
                    Tab(
                        selected = selectedTab == index,
                        onClick = { selectedTab = index },
                        text = {
                            Text(
                                text = "$title ($count)",
                                fontWeight = if (selectedTab == index) FontWeight.Bold else FontWeight.Normal
                            )
                        }
                    )
                }
            }

            LazyColumn(
                modifier = Modifier
                    .fillMaxSize()
                    .weight(1f),
                contentPadding = PaddingValues(20.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp)
            ) {
                val activeCategory = tabs[selectedTab]
                
                when (activeCategory) {
                    DownloadCategory.MULTIMODAL -> {
                        item {
                            Text(stringResource(R.string.vision_models_description), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        multimodalGrouped.forEach { (family, variants) ->
                            item {
                                ModelFamilyCard(
                                    family = family,
                                    variants = variants,
                                    context = context,
                                    viewModel = downloadViewModel,
                                    isMultimodal = true,
                                    onDownload = { downloadViewModel.downloadModel(it) }
                                )
                            }
                        }
                    }
                    DownloadCategory.TEXT -> {
                        item {
                            Text(stringResource(R.string.text_models_description), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        textGrouped.forEach { (family, variants) ->
                            item {
                                ModelFamilyCard(
                                    family = family,
                                    variants = variants,
                                    context = context,
                                    viewModel = downloadViewModel,
                                    isMultimodal = false,
                                    onDownload = { downloadViewModel.downloadModel(it) }
                                )
                            }
                        }
                    }
                    DownloadCategory.ASR -> {
                        item {
                            Text(stringResource(R.string.asr_models_description), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        asrGrouped.forEach { (family, variants) ->
                            item {
                                ModelFamilyCard(
                                    family = family,
                                    variants = variants,
                                    context = context,
                                    viewModel = downloadViewModel,
                                    isMultimodal = false,
                                    onDownload = { downloadViewModel.downloadModel(it) }
                                )
                            }
                        }
                    }
                    DownloadCategory.TTS -> {
                        item {
                            Text(stringResource(R.string.tts_models_description), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        ttsGrouped.forEach { (family, variants) ->
                            item {
                                ModelFamilyCard(
                                    family = family,
                                    variants = variants,
                                    context = context,
                                    viewModel = downloadViewModel,
                                    isMultimodal = false,
                                    onDownload = { downloadViewModel.downloadModel(it) }
                                )
                            }
                        }
                    }
                    DownloadCategory.EMBEDDING -> {
                        item {
                            Text(stringResource(R.string.embedding_models_description), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        embeddingGrouped.forEach { (family, variants) ->
                            item {
                                ModelFamilyCard(
                                    family = family,
                                    variants = variants,
                                    context = context,
                                    viewModel = downloadViewModel,
                                    isMultimodal = false,
                                    onDownload = { downloadViewModel.downloadModel(it) }
                                )
                            }
                        }
                    }
                    DownloadCategory.IMAGE_GENERATION -> {
                        item {
                            Text(stringResource(R.string.image_generation_models_description), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        imageGenGrouped.forEach { (family, variants) ->
                            item {
                                ModelFamilyCard(
                                    family = family,
                                    variants = variants,
                                    context = context,
                                    viewModel = downloadViewModel,
                                    isMultimodal = false,
                                    onDownload = { downloadViewModel.downloadModel(it) }
                                )
                            }
                        }
                    }
                    DownloadCategory.IMAGE_UPSCALE -> {
                        item {
                            Text(stringResource(R.string.image_upscale_models_description), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        imageUpscaleGrouped.forEach { (family, variants) ->
                            item {
                                ModelFamilyCard(
                                    family = family,
                                    variants = variants,
                                    context = context,
                                    viewModel = downloadViewModel,
                                    isMultimodal = false,
                                    onDownload = { downloadViewModel.downloadModel(it) }
                                )
                            }
                        }
                    }
                    DownloadCategory.IMAGE_INPAINTING -> {
                        item {
                            Text(stringResource(R.string.image_inpainting_models_description), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        imageInpaintingGrouped.forEach { (family, variants) ->
                            item {
                                ModelFamilyCard(
                                    family = family,
                                    variants = variants,
                                    context = context,
                                    viewModel = downloadViewModel,
                                    isMultimodal = false,
                                    onDownload = { downloadViewModel.downloadModel(it) }
                                )
                            }
                        }
                    }
                    DownloadCategory.MUSIC_GENERATION -> {
                        item {
                            Text(stringResource(R.string.music_generation_models_description), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        musicGenGrouped.forEach { (family, variants) ->
                            item {
                                ModelFamilyCard(
                                    family = family,
                                    variants = variants,
                                    context = context,
                                    viewModel = downloadViewModel,
                                    isMultimodal = false,
                                    onDownload = { downloadViewModel.downloadModel(it) }
                                )
                            }
                        }
                    }
                    DownloadCategory.VIDEO_GENERATION -> {
                        item {
                            Text(stringResource(R.string.video_generation_models_description), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        videoGenGrouped.forEach { (family, variants) ->
                            item {
                                ModelFamilyCard(
                                    family = family,
                                    variants = variants,
                                    context = context,
                                    viewModel = downloadViewModel,
                                    isMultimodal = false,
                                    onDownload = { downloadViewModel.downloadModel(it) }
                                )
                            }
                        }
                    }
                }
                
                item {
                    Spacer(modifier = Modifier.height(80.dp))
                }
            }
        }
        
        if (showStorageDialog) {
            com.llmhub.llmhub.components.ModelStorageDialog(onDismiss = { showStorageDialog = false }, onMoved = {})
        }

        // Import External Model Dialog
        if (showImportDialog) {
            ImportExternalModelDialog(
                onDismiss = { showImportDialog = false },
                onSearchHuggingFace = { query, format, page -> downloadViewModel.searchHuggingFaceFiles(query, format, page) },
                onDownloadHuggingFace = { name, format, main, projector, vision, contextSize, mtp ->
                    downloadViewModel.downloadHuggingFaceImport(name, format, main, projector, vision, contextSize, mtp)
                    showImportDialog = false
                },
                onImport = { externalModel, projectorUri ->
                    val success = downloadViewModel.addExternalModel(externalModel)
                    if (success) {
                        // If a projector URI was provided, copy it asynchronously in the ViewModel
                        if (projectorUri != null && externalModel.supportsVision && externalModel.modelFormat.equals("gguf", ignoreCase = true)) {
                            downloadViewModel.importVisionProjector(externalModel.name, projectorUri)
                        }
                        showImportDialog = false
                    }
                    success
                }
            )
        }
        
        // Error Dialog
        errorDialogInfo?.let { (modelName, errorMessage) ->
            AlertDialog(
                onDismissRequest = { errorDialogInfo = null },
                title = { Text(stringResource(R.string.error) + ": " + modelName) },
                text = { Text(errorMessage) },
                confirmButton = {
                    TextButton(onClick = { errorDialogInfo = null }) {
                        Text(stringResource(android.R.string.ok))
                    }
                }
            )
        }
    }
}

@Composable
private fun ModelFamilyCard(
    family: String,
    variants: List<LLMModel>,
    context: Context,
    viewModel: ModelDownloadViewModel,
    isMultimodal: Boolean,
    onDownload: (LLMModel) -> Unit = { viewModel.downloadModel(it) }
) {
    var expanded by remember { mutableStateOf(false) }
    
    ModernCard(
        onClick = { expanded = !expanded }
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = family,
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                    color = MaterialTheme.colorScheme.onSurface
                )
                
                // Render all capability + hardware badges as a 2-column grid for vertical alignment
                val hasThinking = variants.any {
                    it.name.contains("Thinking", ignoreCase = true) ||
                    it.name.contains("gpt-oss", ignoreCase = true) ||
                    it.name.contains("gpt_oss", ignoreCase = true)
                }
                val tertiaryColor = MaterialTheme.colorScheme.tertiary
                val secondaryColor = MaterialTheme.colorScheme.secondary
                val primaryColor = MaterialTheme.colorScheme.primary
                val variantLabel = variants.size.toString() + " " +
                    if (variants.size > 1) stringResource(R.string.variants) else stringResource(R.string.variant)
                val badges = buildList<Triple<ImageVector, String, Color>> {
                    if (variants.any { it.supportsVision })
                        add(Triple(Icons.Default.RemoveRedEye, stringResource(R.string.vision), tertiaryColor))
                    if (variants.any { it.supportsAudio })
                        add(Triple(Icons.Default.Mic, stringResource(R.string.audio_support), tertiaryColor))
                    if (hasThinking)
                        add(Triple(Icons.Default.Psychology, stringResource(R.string.thinking_label), tertiaryColor))
                    if (variants.any { it.supportsGpu })
                        add(Triple(Icons.Default.Speed, stringResource(R.string.gpu), secondaryColor))
                    if (variants.any { shouldShowNpuBadge(it) })
                        add(Triple(Icons.Default.Bolt, "NPU", secondaryColor))
                    add(Triple(Icons.Default.Storage, variantLabel, primaryColor))
                }
                Column(
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                    modifier = Modifier.padding(top = 8.dp)
                ) {
                    badges.chunked(2).forEach { row ->
                        Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                            row.forEach { (icon, label, tint) ->
                                IconWithLabel(
                                    icon = icon,
                                    label = label,
                                    tint = tint
                                )
                            }
                        }
                    }
                }
            }
            
            Icon(
                imageVector = if (expanded) Icons.Default.ExpandLess else Icons.Default.ExpandMore,
                contentDescription = if (expanded) stringResource(R.string.collapse) else stringResource(R.string.expand),
                modifier = Modifier.size(24.dp),
                tint = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
        
        AnimatedVisibility(
            visible = expanded,
            enter = expandVertically(animationSpec = tween(300)) + fadeIn(),
            exit = shrinkVertically(animationSpec = tween(300)) + fadeOut()
        ) {
            Column(
                modifier = Modifier
                    .padding(top = 16.dp)
                    .animateContentSize(),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                // A GGUF family with a Q4_0 build lists it first, marked as recommended.
                val hasOtherVariants = variants.size > 1
                variants.sortedBy { if (isRecommendedGgufVariant(it)) 0 else 1 }.forEach { model ->
                    ModelVariantItem(
                        model = model,
                        context = context,
                        recommended = hasOtherVariants && isRecommendedGgufVariant(model),
                        onDownload = { onDownload(it) },
                        onCancel = { viewModel.cancelDownload(it) },
                        onPause = { viewModel.pauseDownload(it) },
                        onResume = { viewModel.resumeDownload(it) },
                        onDelete = { viewModel.deleteModel(it) },
                        onSavePromptTemplate = { viewModel.updatePromptTemplate(model.name, it) }
                    )
                }
            }
        }
    }
}

/** Plain Q4_0 (not the Q4_0_4_4 / Q4_0_4_8 / Q4_0_8_8 repacks). */
private val PLAIN_Q4_0 = Regex("(?<![A-Za-z0-9])Q4_0(?![A-Za-z0-9_])", RegexOption.IGNORE_CASE)

/** The plain Q4_0 build of a GGUF model: the recommended variant of its family. */
private fun isRecommendedGgufVariant(model: LLMModel): Boolean =
    model.modelFormat == "gguf" && PLAIN_Q4_0.containsMatchIn(model.name)

@Composable
private fun ModelVariantItem(
    model: LLMModel,
    context: Context,
    recommended: Boolean = false,
    onDownload: (LLMModel) -> Unit,
    onCancel: (LLMModel) -> Unit,
    onPause: (LLMModel) -> Unit,
    onResume: (LLMModel) -> Unit,
    onDelete: (LLMModel) -> Unit,
    onSavePromptTemplate: ((String?) -> Unit)? = null
) {
    val scope = rememberCoroutineScope()
    var exportError by remember { mutableStateOf<String?>(null) }
    var pendingExportFile by remember { mutableStateOf<File?>(null) }
    var pendingTempZip by remember { mutableStateOf<File?>(null) }

    fun cleanupPendingTempZip() {
        pendingTempZip?.let { runCatching { it.delete() } }
        pendingTempZip = null
    }

    val exportLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/octet-stream")
    ) { targetUri: Uri? ->
        val source = pendingExportFile
        if (targetUri == null || source == null) {
            cleanupPendingTempZip()
            pendingExportFile = null
            return@rememberLauncherForActivityResult
        }

        scope.launch {
            try {
                withContext(Dispatchers.IO) {
                    context.contentResolver.openOutputStream(targetUri)?.use { output ->
                        FileInputStream(source).use { input ->
                            input.copyTo(output)
                        }
                    } ?: error("Cannot open export destination")
                }
            } catch (e: Exception) {
                exportError = e.message ?: "Export failed"
            } finally {
                cleanupPendingTempZip()
                pendingExportFile = null
            }
        }
    }

    fun startExport() {
        val files = resolveLocalModelFiles(model, context)
        if (files.isEmpty()) {
            exportError = "No local files found for this model"
            return
        }

        if (files.size == 1) {
            cleanupPendingTempZip()
            pendingExportFile = files.first()
            exportLauncher.launch(files.first().name)
            return
        }

        scope.launch {
            try {
                val zipFile = withContext(Dispatchers.IO) {
                    createModelExportZip(
                        cacheDir = context.cacheDir,
                        modelName = model.name,
                        files = files
                    )
                }
                pendingTempZip = zipFile
                pendingExportFile = zipFile
                exportLauncher.launch(zipFile.name)
            } catch (e: Exception) {
                exportError = e.message ?: "Export failed"
                cleanupPendingTempZip()
                pendingExportFile = null
            }
        }
    }

    exportError?.let { message ->
        AlertDialog(
            onDismissRequest = { exportError = null },
            title = { Text(stringResource(R.string.error)) },
            text = { Text(message) },
            confirmButton = {
                TextButton(onClick = { exportError = null }) {
                    Text(stringResource(android.R.string.ok))
                }
            }
        )
    }

    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surfaceContainerLow
        ),
        shape = MaterialTheme.shapes.medium
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            // Model name and status
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(
                    modifier = Modifier.weight(1f),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = getModelDisplayName(model, context),
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Medium,
                        color = MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.weight(1f, fill = false)
                    )
                    if (recommended) {
                        StatusChip(
                            text = stringResource(R.string.recommended_variant),
                            containerColor = MaterialTheme.colorScheme.primaryContainer,
                            contentColor = MaterialTheme.colorScheme.onPrimaryContainer
                        )
                    }
                }
                
                when {
                    model.isDownloaded && model.source == "Custom" -> StatusChip(
                        text = stringResource(R.string.ready_to_use),
                        containerColor = MaterialTheme.colorScheme.primaryContainer,
                        contentColor = MaterialTheme.colorScheme.onPrimaryContainer
                    )
                    model.isDownloaded -> StatusChip(
                        text = stringResource(R.string.downloaded),
                        containerColor = MaterialTheme.colorScheme.tertiaryContainer,
                        contentColor = MaterialTheme.colorScheme.onTertiaryContainer
                    )
                    model.isExtracting -> StatusChip(
                        text = stringResource(R.string.extracting),
                        containerColor = MaterialTheme.colorScheme.primaryContainer,
                        contentColor = MaterialTheme.colorScheme.onPrimaryContainer
                    )
                    model.isDownloading -> StatusChip(
                        text = stringResource(R.string.downloading),
                        containerColor = MaterialTheme.colorScheme.secondaryContainer,
                        contentColor = MaterialTheme.colorScheme.onSecondaryContainer
                    )
                    model.isPaused -> StatusChip(
                        text = stringResource(R.string.paused),
                        containerColor = MaterialTheme.colorScheme.errorContainer,
                        contentColor = MaterialTheme.colorScheme.onErrorContainer
                    )
                    model.downloadProgress > 0f && !model.isDownloaded -> StatusChip(
                        text = stringResource(R.string.partial),
                        containerColor = MaterialTheme.colorScheme.errorContainer,
                        contentColor = MaterialTheme.colorScheme.onErrorContainer
                    )
                    else -> StatusChip(
                        text = stringResource(R.string.not_downloaded),
                        containerColor = MaterialTheme.colorScheme.surfaceVariant,
                        contentColor = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
            
            // Model info
            Row(
                horizontalArrangement = Arrangement.spacedBy(16.dp)
            ) {
                IconWithLabel(
                    icon = Icons.Default.Storage,
                    label = if (com.llmhub.llmhub.data.AsrModels.isMlKit(model)) stringResource(R.string.model_system_managed)
                        else formatFileSize(model.sizeBytes),
                    tint = MaterialTheme.colorScheme.onSurfaceVariant
                )
                
                // Only show RAM requirement for non-imported models
                if (model.source != "Custom") {
                    IconWithLabel(
                        icon = Icons.Default.Memory,
                        label = context.getString(R.string.ram_requirement_format, model.requirements.minRamGB),
                        tint = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
                
                // Show the GPU icon when the model declares GPU support. If the device
                // does not actually support GPU for this model (e.g., Gemma-3n on low-RAM
                // devices), render the icon dimmed to indicate limited availability.
                if (model.supportsGpu) {
                    val gpuAvailable = isGpuSupportedForModel(model, context)
                    IconWithLabel(
                        icon = Icons.Default.Speed,
                        label = stringResource(R.string.gpu),
                        tint = MaterialTheme.colorScheme.secondary
                    )
                }

                if (shouldShowNpuBadge(model)) {
                    IconWithLabel(
                        icon = Icons.Default.Bolt,
                        label = "NPU",
                        tint = MaterialTheme.colorScheme.secondary
                    )
                }
            }
            
            // Progress indicator for downloading models
            if ((model.isDownloading || model.isExtracting) && model.downloadProgress > 0f) {
                ModernProgressIndicator(
                    progress = model.downloadProgress,
                    modifier = Modifier.padding(top = 8.dp)
                )
                
                // Download speed and size info
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    val totalDisplayBytes = model.totalBytes ?: model.sizeBytes
                    if (model.isExtracting) {
                        // Show extracting status
                        Text(
                            text = stringResource(R.string.extracting_model),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.primary
                        )
                    } else if (totalDisplayBytes > 0) {
                        Text(
                            text = "${formatFileSize(model.downloadedBytes)} / ${formatFileSize(totalDisplayBytes)}",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    } else {
                        Text(
                            text = formatFileSize(model.downloadedBytes),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }

                    if (!model.isExtracting) {
                        Text(
                            text = formatSpeed(model.downloadSpeedBytesPerSec ?: 0),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.primary
                        )
                    }
                }
            } else if ((model.isPaused || model.downloadProgress > 0f || model.downloadedBytes > 0L) && !model.isDownloading && !model.isDownloaded) {
                // Paused or partial download - show progress even when paused or when only downloadedBytes is set
                ModernProgressIndicator(
                    progress = (if (model.downloadProgress > 0f) model.downloadProgress else if (model.totalBytes != null && model.totalBytes!! > 0) {
                        (model.downloadedBytes.toFloat() / model.totalBytes!!.toFloat()).coerceIn(0f, 0.99f)
                    } else 0.0001f).coerceIn(0f, 0.99f),
                    modifier = Modifier.padding(top = 8.dp)
                )

                Text(
                    text = if (model.isPaused) {
                        context.getString(R.string.paused_downloaded_format, formatFileSize(model.downloadedBytes))
                    } else if (model.downloadedBytes > 0L) {
                        context.getString(R.string.partial_downloaded_format, formatFileSize(model.downloadedBytes))
                    } else {
                        context.getString(R.string.partial)
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            // Imported GGUF models: the user's own chat format (llama.cpp is the only engine that takes it).
            if (onSavePromptTemplate != null && model.source == "Custom" && model.modelFormat == "gguf" && model.isDownloaded) {
                PromptTemplateSection(model = model, onSave = onSavePromptTemplate)
            }

            // Action button
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.End
            ) {
                when {
                    model.isDownloaded && model.source == "Custom" -> {
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedButton(onClick = { startExport() }) {
                                Icon(Icons.Default.IosShare, contentDescription = null, modifier = Modifier.size(18.dp))
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(stringResource(R.string.export))
                            }
                            OutlinedButton(
                                onClick = { onDelete(model) },
                                colors = ButtonDefaults.outlinedButtonColors(
                                    contentColor = MaterialTheme.colorScheme.error
                                ),
                                border = BorderStroke(1.dp, MaterialTheme.colorScheme.error)
                            ) {
                                Icon(
                                    Icons.Default.Remove,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(stringResource(R.string.remove))
                            }
                        }
                    }
                    
                    // System-managed (ML Kit): nothing of ours on disk to export or delete.
                    model.isDownloaded && com.llmhub.llmhub.data.AsrModels.isMlKit(model) -> Unit

                    model.isDownloaded -> {
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedButton(onClick = { startExport() }) {
                                Icon(Icons.Default.IosShare, contentDescription = null, modifier = Modifier.size(18.dp))
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(stringResource(R.string.export))
                            }
                            OutlinedButton(
                                onClick = { onDelete(model) },
                                colors = ButtonDefaults.outlinedButtonColors(
                                    contentColor = MaterialTheme.colorScheme.error
                                ),
                                border = BorderStroke(1.dp, MaterialTheme.colorScheme.error)
                            ) {
                                Icon(
                                    Icons.Default.Delete,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(stringResource(R.string.delete))
                            }
                        }
                    }
                    
                    model.isDownloading -> {
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedButton(
                                onClick = { onCancel(model) },
                                colors = ButtonDefaults.outlinedButtonColors(
                                    contentColor = MaterialTheme.colorScheme.error
                                ),
                                border = BorderStroke(1.dp, MaterialTheme.colorScheme.error)
                            ) {
                                Icon(
                                    Icons.Default.Cancel,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(stringResource(R.string.cancel))
                            }
                            
                            // Disable pause button during extraction (can't pause/resume extraction)
                            Button(
                                onClick = { onPause(model) },
                                enabled = !model.isExtracting,
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = MaterialTheme.colorScheme.secondary
                                )
                            ) {
                                Icon(
                                    Icons.Default.Pause,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(stringResource(R.string.pause_download))
                            }
                        }
                    }
                    
                    model.isPaused || (model.downloadProgress > 0f && !model.isDownloading && !model.isDownloaded) -> {
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            OutlinedButton(
                                onClick = { onCancel(model) },
                                colors = ButtonDefaults.outlinedButtonColors(
                                    contentColor = MaterialTheme.colorScheme.error
                                ),
                                border = BorderStroke(1.dp, MaterialTheme.colorScheme.error),
                                modifier = Modifier
                                    .weight(1f)
                                    .height(40.dp),
                                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp)
                            ) {
                                Icon(
                                    Icons.Default.Clear,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                                Spacer(modifier = Modifier.width(6.dp))
                                Text(
                                    text = stringResource(R.string.clear),
                                    style = MaterialTheme.typography.labelLarge
                                )
                            }
                            
                            Button(
                                onClick = { onResume(model) },
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = MaterialTheme.colorScheme.primary
                                ),
                                modifier = Modifier
                                    .weight(1f)
                                    .height(40.dp),
                                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp)
                            ) {
                                Icon(
                                    Icons.Default.PlayArrow,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                                Spacer(modifier = Modifier.width(6.dp))
                                Text(
                                    text = if (model.isPaused) stringResource(R.string.continue_download) else stringResource(R.string.resume_download),
                                    style = MaterialTheme.typography.labelLarge
                                )
                            }
                        }
                    }
                    
                    else -> {
                        Button(
                            onClick = { onDownload(model) },
                            colors = ButtonDefaults.buttonColors(
                                containerColor = MaterialTheme.colorScheme.primary
                            )
                        ) {
                            Icon(
                                Icons.Default.CloudDownload,
                                contentDescription = null,
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(modifier = Modifier.width(8.dp))
                            Text(stringResource(R.string.download))
                        }
                    }
                }
            }
        }
    }
}

/** The imported model's prompt template, a short preview and an Edit button that opens [PromptTemplateDialog]. */
@Composable
private fun PromptTemplateSection(model: LLMModel, onSave: (String?) -> Unit) {
    var editing by remember { mutableStateOf(false) }
    val template = model.promptTemplate?.takeIf { it.isNotBlank() }

    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(
                Icons.Default.FormatQuote,
                contentDescription = null,
                modifier = Modifier.size(16.dp),
                tint = MaterialTheme.colorScheme.onSurfaceVariant
            )
            Spacer(modifier = Modifier.width(6.dp))
            Text(
                text = stringResource(R.string.prompt_template),
                style = MaterialTheme.typography.labelLarge,
                color = MaterialTheme.colorScheme.onSurface,
                modifier = Modifier.weight(1f)
            )
            TextButton(onClick = { editing = true }) {
                Icon(Icons.Default.Edit, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(modifier = Modifier.width(4.dp))
                Text(stringResource(R.string.edit))
            }
        }
        if (template != null) {
            Surface(
                color = MaterialTheme.colorScheme.surfaceContainerHigh,
                shape = MaterialTheme.shapes.small,
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(
                    text = template,
                    style = MaterialTheme.typography.bodySmall.copy(fontFamily = androidx.compose.ui.text.font.FontFamily.Monospace),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 3,
                    overflow = androidx.compose.ui.text.style.TextOverflow.Ellipsis,
                    modifier = Modifier.padding(8.dp)
                )
            }
        } else {
            Text(
                text = stringResource(R.string.prompt_template_none),
                style = MaterialTheme.typography.bodySmall,
                fontStyle = androidx.compose.ui.text.font.FontStyle.Italic,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
    }

    if (editing) {
        PromptTemplateDialog(
            initial = template.orEmpty(),
            onDismiss = { editing = false },
            onSave = {
                onSave(it)
                editing = false
            }
        )
    }
}

@Composable
private fun PromptTemplateDialog(initial: String, onDismiss: () -> Unit, onSave: (String?) -> Unit) {
    var text by remember { mutableStateOf(initial) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(stringResource(R.string.edit_prompt_template)) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(
                    value = text,
                    onValueChange = { text = it },
                    placeholder = {
                        Text(
                            stringResource(R.string.prompt_template_placeholder),
                            style = MaterialTheme.typography.bodySmall.copy(fontFamily = androidx.compose.ui.text.font.FontFamily.Monospace)
                        )
                    },
                    textStyle = MaterialTheme.typography.bodyMedium.copy(fontFamily = androidx.compose.ui.text.font.FontFamily.Monospace),
                    minLines = 5,
                    maxLines = 12,
                    modifier = Modifier.fillMaxWidth()
                )
                Text(
                    text = stringResource(R.string.prompt_template_hint),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                if (text.isNotEmpty()) {
                    TextButton(
                        onClick = { text = "" },
                        colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error)
                    ) {
                        Text(stringResource(R.string.clear))
                    }
                }
            }
        },
        confirmButton = {
            TextButton(onClick = { onSave(text.takeIf { it.isNotBlank() }) }) {
                Text(stringResource(R.string.save))
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text(stringResource(R.string.cancel))
            }
        }
    )
}

private fun resolveLocalModelFiles(model: LLMModel, context: Context): List<File> {
    val files = mutableListOf<File>()
    val modelsDir = File(context.filesDir, "models")
    val sdModelsDir = File(context.filesDir, "sd_models")

    if (model.isVideoGenerationModel()) {
        val dir = model.bundleDirectory(context)
        if (dir.exists() && dir.isDirectory) {
            files += dir.listFiles()?.filter { it.isFile } ?: emptyList()
        }
        return files.sortedBy { it.name.lowercase() }
    }

    if (model.category == com.llmhub.llmhub.data.InpaintModels.CATEGORY) {
        val dir = com.llmhub.llmhub.data.InpaintModels.modelDir(context, model)
        if (dir.exists() && dir.isDirectory) {
            files += dir.listFiles()?.filter { it.isFile } ?: emptyList()
        }
        return files
    }

    if (model.category == "image_upscale") {
        val upscalerModelsDir = File(context.filesDir, "upscaler_models")
        val safeName = model.name.replace(Regex("[^a-zA-Z0-9_\\-]"), "_")
        val dir = File(upscalerModelsDir, safeName)
        if (dir.exists() && dir.isDirectory) {
            files += dir.listFiles()?.filter { it.isFile } ?: emptyList()
        }
        return files
    }

    when (model.modelFormat.lowercase()) {
        "qnn_npu", "mnn_cpu", "litert_npu" -> {
            val modelDir = File(sdModelsDir, model.name.replace(" ", "_"))
            if (modelDir.exists() && modelDir.isDirectory) {
                files += modelDir.walkTopDown().filter { it.isFile }.toList()
            }
        }

        "image_generator" -> {
            val binsDir = File(context.filesDir, "image_generator/bins")
            if (binsDir.exists() && binsDir.isDirectory) {
                files += binsDir.listFiles()?.filter { it.isFile } ?: emptyList()
            }
        }

        "onnx" -> {
            if (model.additionalFiles.isNotEmpty()) {
                val modelDirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
                val modelDir = File(modelsDir, modelDirName)
                if (modelDir.exists() && modelDir.isDirectory) {
                    files += modelDir.listFiles()?.filter { it.isFile } ?: emptyList()
                }
            }

            if (files.isEmpty()) {
                val primary = File(modelsDir, model.localFileName())
                if (primary.exists()) files += primary
            }
        }

        "gguf" -> {
            if (model.additionalFiles.isNotEmpty()) {
                val modelDirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
                val modelDir = File(modelsDir, modelDirName)
                if (modelDir.exists() && modelDir.isDirectory) {
                    files += modelDir.listFiles()?.filter { it.isFile } ?: emptyList()
                }
            }

            if (files.isEmpty()) {
                val primary = File(modelsDir, model.localFileName())
                if (primary.exists()) files += primary

                val legacy = File(modelsDir, "${model.name.replace(" ", "_")}.gguf")
                if (legacy.exists()) files += legacy
            }
        }

        else -> {
            val primary = File(modelsDir, model.localFileName())
            if (primary.exists()) files += primary
        }
    }

    if (model.source == "Custom") {
        runCatching {
            val uri = Uri.parse(model.url)
            if (uri.scheme == "file") {
                val customFile = File(requireNotNull(uri.path))
                if (customFile.exists()) files += customFile
            }
        }
    }

    return files
        .distinctBy { it.absolutePath }
        .filter { it.exists() && it.isFile }
        .sortedBy { it.name.lowercase() }
}

private fun createModelExportZip(cacheDir: File, modelName: String, files: List<File>): File {
    val safeModel = modelName.replace(Regex("[^a-zA-Z0-9_.-]"), "_")
    val zipFile = File(cacheDir, "${safeModel}_${System.currentTimeMillis()}.zip")

    ZipOutputStream(FileOutputStream(zipFile)).use { zos ->
        files.forEach { file ->
            zos.putNextEntry(ZipEntry(file.name))
            FileInputStream(file).use { input ->
                input.copyTo(zos)
            }
            zos.closeEntry()
        }
    }

    return zipFile
}

private fun formatFileSize(bytes: Long): String {
    return when {
        bytes >= 1024 * 1024 * 1024 -> String.format("%.1f GB", bytes / (1024.0 * 1024.0 * 1024.0))
        bytes >= 1024 * 1024 -> String.format("%.0f MB", bytes / (1024.0 * 1024.0))
        else -> String.format("%.0f KB", bytes / 1024.0)
    }
}

private fun formatSpeed(bytesPerSec: Long): String {
    if (bytesPerSec <= 0) return "0 KB/s"
    val mb = bytesPerSec / (1024.0 * 1024.0)
    return if (mb >= 1) {
        String.format("%.1f MB/s", mb)
    } else {
        val kb = bytesPerSec / 1024.0
        String.format("%.0f KB/s", kb)
    }
}

private fun getModelDisplayName(model: LLMModel, context: Context): String {
    if (model.name == com.llmhub.llmhub.data.PocketTtsModel.NAME) {
        return java.util.Locale.forLanguageTag("en").getDisplayLanguage(java.util.Locale.getDefault()) + " · ONNX"
    }
    // Extract the part in parentheses from the model name
    val nameInParentheses = model.name.substringAfter("(").substringBefore(")")
    
    // Check if it's a capabilities description we need to translate
    when {
        nameInParentheses.equals("Vision+Audio+Text", ignoreCase = true) -> {
            return context.getString(R.string.vision_audio_text)
        }
        nameInParentheses.equals("Vision+Text", ignoreCase = true) -> {
            return context.getString(R.string.vision_text)
        }
        nameInParentheses.equals("Audio+Text", ignoreCase = true) -> {
            return context.getString(R.string.audio_text)
        }
        else -> {
            // For other formats like "INT4, 2k", return as-is
            return nameInParentheses
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun ImportExternalModelDialog(
    onDismiss: () -> Unit,
    onSearchHuggingFace: suspend (String, String, Int) -> List<com.llmhub.llmhub.viewmodels.HuggingFaceModelFile>,
    onDownloadHuggingFace: (String, String, com.llmhub.llmhub.viewmodels.HuggingFaceModelFile, com.llmhub.llmhub.viewmodels.HuggingFaceModelFile?, Boolean, Int, Boolean) -> Unit,
    onImport: (LLMModel, Uri?) -> Boolean
) {
    val context = LocalContext.current
    var modelName by remember { mutableStateOf("") }
    var selectedFileUri by remember { mutableStateOf<Uri?>(null) }
    var selectedFileName by remember { mutableStateOf("") }
    var selectedVisionProjectorUri by remember { mutableStateOf<Uri?>(null) }
    var selectedVisionProjectorName by remember { mutableStateOf("") }
    var supportsVision by remember { mutableStateOf(false) }
    var supportsAudio by remember { mutableStateOf(false) }
    var supportsGpu by remember { mutableStateOf(false) }
    var supportsMtp by remember { mutableStateOf(false) }
    var modelFormat by remember { mutableStateOf(ModelFormat.GGUF) }
    // Image generation files (checkpoints, LoRAs, encoders, prompt lists) import into ImageExtrasStore instead.
    var imageKind by remember { mutableStateOf<String?>(null) }
    var importingImageFile by remember { mutableStateOf(false) }
    var contextWindowSize by remember { mutableStateOf("2048") }
    var huggingFaceQuery by remember { mutableStateOf("") }
    var huggingFaceResults by remember { mutableStateOf<List<com.llmhub.llmhub.viewmodels.HuggingFaceModelFile>>(emptyList()) }
    var selectedHuggingFaceModel by remember { mutableStateOf<com.llmhub.llmhub.viewmodels.HuggingFaceModelFile?>(null) }
    var selectedHuggingFaceProjector by remember { mutableStateOf<com.llmhub.llmhub.viewmodels.HuggingFaceModelFile?>(null) }
    var isSearchingHuggingFace by remember { mutableStateOf(false) }
    var huggingFacePage by remember { mutableStateOf(0) }
    val coroutineScope = rememberCoroutineScope()
    
    var showError by remember { mutableStateOf(false) }
    var errorMessage by remember { mutableStateOf("") }
    
    val filePickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        uri?.let {
            // Try to get filename from content resolver first, fallback to lastPathSegment
            val fileName = try {
                context.contentResolver.query(it, null, null, null, null)?.use { cursor ->
                    if (cursor.moveToFirst()) {
                        val nameIndex = cursor.getColumnIndex(android.provider.OpenableColumns.DISPLAY_NAME)
                        if (nameIndex >= 0) cursor.getString(nameIndex) else null
                    } else null
                } ?: it.lastPathSegment ?: "Unknown file"
            } catch (e: Exception) {
                it.lastPathSegment ?: "Unknown file"
            }
            
            val fileExtension = fileName.substringAfterLast(".", "").lowercase()
            
            // Debug logging
            Log.d("ModelImport", "Selected URI: $it")
            Log.d("ModelImport", "Extracted fileName: $fileName")
            Log.d("ModelImport", "Derived fileExtension: $fileExtension")
            
            // Validate file format
            val allowedExtensions = imageKind?.let { kind -> ImageExtrasStore.extensions(kind) } ?: setOf("litertlm", "gguf", "zip")
            if (fileExtension !in allowedExtensions) {
                showError = true
                errorMessage = context.getString(R.string.unsupported_file_format)
                return@let
            }
            
            selectedFileUri = it
            if (imageKind != null && modelName.isBlank()) modelName = fileName.substringBeforeLast('.')
            // Show first few words of filename, max 20 characters
            selectedFileName = if (fileName.length > 20) {
                fileName.take(20) + "..."
            } else {
                fileName
            }
            
            // Request persistent permission for the URI
            try {
                context.contentResolver.takePersistableUriPermission(
                    it,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION
                )
                Log.d("ModelDownloadScreen", "Successfully took persistent permission for URI: $it")
            } catch (e: Exception) {
                Log.w("ModelDownloadScreen", "Could not take persistent permission for URI: ${e.message}")
            }
        }
    }

    // Separate launcher for selecting a Vision Projector file (mmproj / gguf projector)
    val visionProjectorLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        uri?.let {
            val fileName = try {
                context.contentResolver.query(it, null, null, null, null)?.use { cursor ->
                    if (cursor.moveToFirst()) {
                        val nameIndex = cursor.getColumnIndex(android.provider.OpenableColumns.DISPLAY_NAME)
                        if (nameIndex >= 0) cursor.getString(nameIndex) else null
                    } else null
                } ?: it.lastPathSegment ?: "Unknown file"
            } catch (e: Exception) {
                it.lastPathSegment ?: "Unknown file"
            }
            selectedVisionProjectorUri = it
            selectedVisionProjectorName = if (fileName.length > 20) fileName.take(20) + "..." else fileName
            try {
                context.contentResolver.takePersistableUriPermission(
                    it,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION
                )
            } catch (e: Exception) {
                Log.w("ModelDownloadScreen", "Could not take persistent permission for projector URI: ${e.message}")
            }
        }
    }

        val keyboardController = LocalSoftwareKeyboardController.current
        
        AlertDialog(
            onDismissRequest = {
                if (importingImageFile) return@AlertDialog
                keyboardController?.hide()
                onDismiss()
            },
            title = {
                Text(
                    text = stringResource(R.string.import_external_model),
                    style = MaterialTheme.typography.headlineSmall,
                    fontWeight = FontWeight.Bold
                )
            },
            text = {
                LazyColumn(
                    verticalArrangement = Arrangement.spacedBy(16.dp),
                    modifier = Modifier
                        .heightIn(max = 400.dp)
                        .clickable { keyboardController?.hide() }
                ) {
                item {
                    OutlinedTextField(
                        value = modelName,
                        onValueChange = { modelName = it },
                        label = { Text(stringResource(R.string.model_name)) },
                        isError = modelName.isBlank(),
                        supportingText = if (modelName.isBlank()) {
                            { Text(stringResource(R.string.model_name_required)) }
                        } else null,
                        modifier = Modifier.fillMaxWidth()
                    )
                }

                if (imageKind == null && (modelFormat == ModelFormat.GGUF || modelFormat == ModelFormat.LITERTLM)) item {
                    OutlinedTextField(
                        value = huggingFaceQuery,
                        onValueChange = { huggingFaceQuery = it },
                        label = { Text(stringResource(R.string.search_huggingface)) },
                        trailingIcon = {
                            IconButton(onClick = {
                                coroutineScope.launch {
                                    isSearchingHuggingFace = true
                                    try {
                                        huggingFacePage = 0
                                        selectedHuggingFaceModel = null
                                        selectedHuggingFaceProjector = null
                                        huggingFaceResults = onSearchHuggingFace(huggingFaceQuery, modelFormat.name.lowercase(), 0)
                                    }
                                    catch (e: Exception) { showError = true; errorMessage = e.message ?: context.getString(R.string.huggingface_search_failed) }
                                    isSearchingHuggingFace = false
                                }
                            }, enabled = huggingFaceQuery.isNotBlank() && !isSearchingHuggingFace) {
                                if (isSearchingHuggingFace) CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
                                else Icon(Icons.Default.Search, contentDescription = stringResource(R.string.search_huggingface))
                            }
                        }, modifier = Modifier.fillMaxWidth()
                    )
                }

                if (imageKind == null && (modelFormat == ModelFormat.GGUF || modelFormat == ModelFormat.LITERTLM)) {
                val nonProjectorResults = huggingFaceResults.filter { !it.isProjector }
                val pageSize = 10
                val totalPages = ((nonProjectorResults.size + pageSize - 1) / pageSize).coerceAtLeast(1)
                val pagedResults = nonProjectorResults.drop(huggingFacePage * pageSize).take(pageSize)
                pagedResults.forEach { file ->
                    item {
                        TextButton(onClick = {
                            selectedHuggingFaceModel = file
                            selectedFileUri = null
                            selectedFileName = file.path
                            modelName = file.path.substringAfterLast('/').substringBeforeLast('.')
                        }, modifier = Modifier.fillMaxWidth()) {
                            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                Text("${file.repo}/${file.path}", maxLines = 1, modifier = Modifier.weight(1f))
                                val sizeStr = android.text.format.Formatter.formatShortFileSize(context, file.sizeBytes)
                                Text(sizeStr, style = MaterialTheme.typography.labelSmall, modifier = Modifier.padding(start = 8.dp))
                            }
                        }
                    }
                }
                if (totalPages > 1) item {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        TextButton(
                            onClick = { huggingFacePage -= 1 },
                            enabled = huggingFacePage > 0
                        ) { Text("‹") }
                        Text("${huggingFacePage + 1} / $totalPages", style = MaterialTheme.typography.labelMedium)
                        TextButton(
                            onClick = { huggingFacePage += 1 },
                            enabled = huggingFacePage < totalPages - 1
                        ) { Text("›") }
                    }
                }
                }
                
                    item {
                        Button(
                            onClick = { filePickerLauncher.launch(arrayOf("*/*")) },
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Icon(
                                imageVector = Icons.Default.AttachFile,
                                contentDescription = null,
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(modifier = Modifier.width(8.dp))
                            Text(
                                if (selectedFileName.isNotBlank()) selectedFileName
                                else stringResource(R.string.select_model_file)
                            )
                        }
                    }

                    if (importingImageFile) item { LinearProgressIndicator(modifier = Modifier.fillMaxWidth()) }

                    // If user enabled Supports Vision, show a file selector for the Vision Projector
                    if (modelFormat == ModelFormat.GGUF && supportsVision) {
                        item {
                            Spacer(modifier = Modifier.height(6.dp))
                            Button(
                                onClick = { visionProjectorLauncher.launch(arrayOf("*/*")) },
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Icon(
                                    imageVector = Icons.Default.PhotoCamera,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                // Show selected projector name when available (same UX as model file button)
                                Text(
                                    if (selectedVisionProjectorName.isNotBlank()) selectedVisionProjectorName
                                    else stringResource(R.string.select) + " Vision Projector"
                                )
                            }


                        }
                    }

                    if (modelFormat == ModelFormat.GGUF && selectedHuggingFaceModel != null) {
                        huggingFaceResults.filter { it.isProjector && it.repo == selectedHuggingFaceModel?.repo }.forEach { file ->
                            item {
                                TextButton(onClick = {
                                    selectedHuggingFaceProjector = file
                                    supportsVision = true
                                }, modifier = Modifier.fillMaxWidth()) {
                                    Text(stringResource(R.string.download_vision_projector) + ": " + file.path, maxLines = 1)
                                }
                            }
                        }
                    }
                    
                    item {
                        Text(
                            text = stringResource(R.string.download_models_from_litert_community),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                    
                    item {
                        val context = LocalContext.current
                        ClickableText(
                            text = AnnotatedString(stringResource(R.string.litert_community_link)),
                            style = TextStyle(
                                color = MaterialTheme.colorScheme.primary,
                                textDecoration = TextDecoration.Underline
                            ),
                            onClick = { offset ->
                                val intent = Intent(Intent.ACTION_VIEW, Uri.parse("https://huggingface.co/litert-community"))
                                context.startActivity(intent)
                            },
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                    
                    item {
                        Text(
                            text = stringResource(R.string.download_image_models_from),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                    
                    item {
                        val context = LocalContext.current
                        ClickableText(
                            text = AnnotatedString(stringResource(R.string.sd_models_link)),
                            style = TextStyle(
                                color = MaterialTheme.colorScheme.primary,
                                textDecoration = TextDecoration.Underline
                            ),
                            onClick = { offset ->
                                val intent = Intent(Intent.ACTION_VIEW, Uri.parse("https://huggingface.co/xororz/sd-qnn/tree/main"))
                                context.startActivity(intent)
                            },
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                    
                    item {
                        Text(
                            text = stringResource(R.string.import_model_warning),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.error,
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                
                
                // Show Vision option for GGUF and other text formats.
                // For GGUF: show only the "Supports Vision" toggle (no GPU/audio toggles).
                if (imageKind != null) {
                    item {
                        Text(
                            text = stringResource(R.string.image_extras_android_help),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                    if (imageKind in setOf("tags", "definitions", "translations")) item {
                        Text(
                            text = stringResource(R.string.image_extras_resource_hint),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                } else if (modelFormat == ModelFormat.GGUF) {
                    item {
                        Row(
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                text = stringResource(R.string.supports_vision),
                                modifier = Modifier.clickable { supportsVision = !supportsVision }
                            )
                            RadioButton(
                                selected = supportsVision,
                                onClick = { supportsVision = !supportsVision }
                            )
                        }
                    }
                } else if (modelFormat != ModelFormat.QNN_NPU) {
                    // Existing behavior for LITERTLM and other text formats
                    item {
                        Row(
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                text = stringResource(R.string.supports_vision),
                                modifier = Modifier.clickable { supportsVision = !supportsVision }
                            )
                            RadioButton(
                                selected = supportsVision,
                                onClick = { supportsVision = !supportsVision }
                            )
                        }
                    }

                    item {
                        Row(
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                text = stringResource(R.string.supports_audio),
                                modifier = Modifier.clickable { supportsAudio = !supportsAudio }
                            )
                            RadioButton(
                                selected = supportsAudio,
                                onClick = { supportsAudio = !supportsAudio }
                            )
                        }
                    }

                    item {
                        Row(
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                text = stringResource(R.string.supports_gpu),
                                modifier = Modifier.clickable { supportsGpu = !supportsGpu }
                            )
                            RadioButton(
                                selected = supportsGpu,
                                onClick = { supportsGpu = !supportsGpu }
                            )
                        }
                    }

                    if (modelFormat == ModelFormat.LITERTLM) {
                        item {
                            Row(
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Text(
                                    text = stringResource(R.string.supports_mtp),
                                    modifier = Modifier.clickable { supportsMtp = !supportsMtp }
                                )
                                RadioButton(
                                    selected = supportsMtp,
                                    onClick = { supportsMtp = !supportsMtp }
                                )
                            }
                        }
                    }
                }
                
                item {
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(16.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        var showFormatMenu by remember { mutableStateOf(false) }
                        
                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .clickable { showFormatMenu = true }
                        ) {
                            OutlinedTextField(
                                value = imageKind?.let { imageExtraLabel(it) } ?: modelFormat.name.lowercase(),
                                onValueChange = { },
                                label = { Text(stringResource(R.string.model_format)) },
                                readOnly = true,
                                trailingIcon = {
                                    Icon(Icons.Default.ArrowDropDown, contentDescription = null)
                                },
                                modifier = Modifier.fillMaxWidth(),
                                enabled = false,
                                colors = OutlinedTextFieldDefaults.colors(
                                    disabledTextColor = MaterialTheme.colorScheme.onSurface,
                                    disabledBorderColor = MaterialTheme.colorScheme.outline,
                                    disabledLabelColor = MaterialTheme.colorScheme.onSurfaceVariant,
                                    disabledTrailingIconColor = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            )
                            
                            DropdownMenu(
                                expanded = showFormatMenu,
                                onDismissRequest = { showFormatMenu = false }
                            ) {
                                ModelFormat.values().forEach { format ->
                                    DropdownMenuItem(
                                        text = { Text(format.name.lowercase()) },
                                        onClick = {
                                        modelFormat = format
                                        imageKind = null
                                        huggingFaceResults = emptyList()
                                        huggingFacePage = 0
                                        if (format != ModelFormat.GGUF) {
                                            supportsVision = false
                                            selectedVisionProjectorUri = null
                                            selectedHuggingFaceProjector = null
                                        }
                                            showFormatMenu = false
                                        }
                                    )
                                }
                                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))
                                // Only imports that run on their own; add-ons (LoRA, encoders, prompt
                                // lists) are added in Image Generator, next to the checkpoint they modify.
                                ImageExtrasStore.modelKinds.forEach { kind ->
                                    DropdownMenuItem(
                                        text = { Text(imageExtraLabel(kind)) },
                                        onClick = {
                                            imageKind = kind
                                            huggingFaceResults = emptyList()
                                            huggingFacePage = 0
                                            selectedHuggingFaceModel = null
                                            selectedFileUri = null
                                            selectedFileName = ""
                                            supportsVision = false
                                            selectedVisionProjectorUri = null
                                            selectedHuggingFaceProjector = null
                                            showFormatMenu = false
                                        }
                                    )
                                }
                            }
                        }
                        
                        // GGUF context length comes from its file header after import/download.
                        if (imageKind == null && (modelFormat == ModelFormat.LITERTLM)) {
                            val contextWindowError = contextWindowSize.toIntOrNull() == null || contextWindowSize.toIntOrNull()!! <= 0
                            val contextWindowErrorText = stringResource(R.string.context_window_size_invalid)
                            
                            OutlinedTextField(
                                value = contextWindowSize,
                                onValueChange = { contextWindowSize = it },
                                label = { Text(stringResource(R.string.context_window_size)) },
                                isError = contextWindowError,
                                supportingText = if (contextWindowError) {
                                    { Text(contextWindowErrorText) }
                                } else null,
                                modifier = Modifier.weight(1f)
                            )
                        }
                    }
                }
                
            }
        },
        confirmButton = {
            Button(
                onClick = {
                    imageKind?.let { kind ->
                        val uri = selectedFileUri ?: return@Button
                        importingImageFile = true
                        coroutineScope.launch {
                            try {
                                val store = ImageExtrasStore(context)
                                store.add(withContext(Dispatchers.IO) { store.importFile(uri, kind, modelName) })
                                onDismiss()
                            } catch (e: Exception) {
                                Log.w("ModelImport", "Image file import failed: ${e.message}")
                                showError = true
                                errorMessage = context.getString(R.string.image_extras_invalid)
                            } finally {
                                importingImageFile = false
                            }
                        }
                        return@Button
                    }
                    selectedHuggingFaceModel?.let { remote ->
                        if (modelName.isNotBlank()) {
                            val contextSize = if (modelFormat == ModelFormat.GGUF) 4096 else contextWindowSize.toIntOrNull() ?: 4096
                            onDownloadHuggingFace(modelName, modelFormat.name.lowercase(), remote, selectedHuggingFaceProjector, supportsVision, contextSize, supportsMtp)
                        }
                        return@Button
                    }
                    // Validate inputs
                    val nameValid = modelName.isNotBlank()
                    val fileValid = selectedFileUri != null
                    // Only formats without GGUF header metadata need a manual context value.
                    val contextValid = if (modelFormat == ModelFormat.LITERTLM) {
                        contextWindowSize.toIntOrNull() != null && contextWindowSize.toIntOrNull()!! > 0
                    } else {
                        true // Image models don't need context window
                    }
                    
                    if (!nameValid || !fileValid || !contextValid) {
                        showError = true
                        errorMessage = "Please fix the errors above"
                        return@Button
                    }
                    
                    // Get file size from URI
                    val fileSize = selectedFileUri?.let { uri ->
                        try {
                            context.contentResolver.query(uri, null, null, null, null)?.use { cursor ->
                                if (cursor.moveToFirst()) {
                                    val sizeIndex = cursor.getColumnIndex(android.provider.OpenableColumns.SIZE)
                                    if (sizeIndex >= 0) cursor.getLong(sizeIndex) else 0L
                                } else 0L
                            } ?: 0L
                        } catch (e: Exception) {
                            Log.w("ModelDownloadScreen", "Could not get file size: ${e.message}")
                            0L
                        }
                    } ?: 0L
                    
                    // For image models (QNN_NPU), we need to extract the ZIP first
                    if (modelFormat == ModelFormat.QNN_NPU) {
                        // Mark as extracting
                        val externalModel = LLMModel(
                            name = modelName,
                            description = "Custom image generation model: $modelName",
                            url = selectedFileUri.toString(),
                            category = modelFormat.name.lowercase(),
                            sizeBytes = fileSize,
                            source = "Custom",
                            supportsVision = false,
                            supportsAudio = false,
                            supportsGpu = false,
                            requirements = ModelRequirements(
                                minRamGB = 2,
                                recommendedRamGB = 4
                            ),
                            contextWindowSize = 0,
                            modelFormat = modelFormat.name.lowercase(),
                            isDownloaded = false,
                            isDownloading = false,
                            isExtracting = true,
                            downloadProgress = 0.0f
                        )
                        val success = onImport(externalModel, null)
                        if (!success) {
                            showError = true
                            errorMessage = context.getString(R.string.model_name_already_exists, modelName)
                            return@Button
                        }
                    } else {
                        // For text models (LITERTLM, GGUF)
                        // For GGUF: always GPU=true, Vision=false, Audio=false
                        // GGUF can be vision-capable now — allow user to toggle 'Supports Vision' for GGUF as well
                        val actualSupportsVision = supportsVision
                        val actualSupportsAudio = if (modelFormat == ModelFormat.GGUF) false else supportsAudio
                        val actualSupportsGpu = if (modelFormat == ModelFormat.GGUF) true else supportsGpu
                        
                        // Determine category based on capabilities - use "multimodal" if vision/audio, else "text"
                        val modelCategory = if (actualSupportsVision || actualSupportsAudio) "multimodal" else "text"
                        val externalModel = LLMModel(
                            name = modelName,
                            description = "Custom LLM model: $modelName",
                            url = selectedFileUri.toString(),
                            category = modelCategory,
                            sizeBytes = fileSize,
                            source = "Custom",
                            supportsVision = actualSupportsVision,
                            supportsAudio = actualSupportsAudio,
                            supportsGpu = actualSupportsGpu,
                            supportsMtp = if (modelFormat == ModelFormat.LITERTLM) supportsMtp else true,
                            requirements = ModelRequirements(
                                minRamGB = 4,
                                recommendedRamGB = 8
                            ),
                            contextWindowSize = if (modelFormat == ModelFormat.GGUF) 4096 else contextWindowSize.toInt(),
                            modelFormat = modelFormat.name.lowercase(),
                            // projector file will be copied asynchronously by ViewModel after import
                            additionalFiles = emptyList(),
                            isDownloaded = true,
                            isDownloading = false,
                            downloadProgress = 1.0f
                        )
                        val success = onImport(externalModel, selectedVisionProjectorUri)
                        if (!success) {
                            showError = true
                            errorMessage = context.getString(R.string.model_name_already_exists, modelName)
                            return@Button
                        }
                    }
                },
                enabled = !importingImageFile && modelName.isNotBlank() && (selectedFileUri != null || selectedHuggingFaceModel != null)
            ) {
                Text(stringResource(R.string.import_model))
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss, enabled = !importingImageFile) {
                Text(stringResource(R.string.cancel))
            }
        }
    )
    
    // Error dialog
    if (showError) {
        AlertDialog(
            onDismissRequest = { showError = false },
            title = { Text("Error") },
            text = { Text(errorMessage) },
            confirmButton = {
                TextButton(onClick = { showError = false }) {
                    Text("OK")
                }
            }
        )
    }
}
