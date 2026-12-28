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
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import android.content.Context
import android.app.ActivityManager
import com.llmhub.llmhub.ui.components.*
import androidx.compose.ui.res.stringResource
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.DeviceInfo
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import android.net.Uri
import com.llmhub.llmhub.data.localFileName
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

enum class DownloadCategory {
    IMAGE_GENERATION, IMAGE_UPSCALE
}

/**
 * Check if GPU is supported for this model
 * Simplified approach - just use the model's supportsGpu flag
 */
private fun isGpuSupportedForModel(model: LLMModel, context: Context): Boolean {
    return model.supportsGpu
}

private fun is8GenFamilyDeviceForQnn(): Boolean {
    return when (DeviceInfo.getChipsetSuffix()) {
        "8gen1", "8gen2", "8gen3", "8gen4", "8gen5", "8gen6" -> true
        else -> false
    }
}

private fun shouldShowNpuBadge(model: LLMModel): Boolean {
    val format = model.modelFormat.lowercase()
    return when (format) {
        // QNN models (listed + imported) on 8 Gen 1/2/3/4-class devices
        "qnn_npu" -> is8GenFamilyDeviceForQnn()
        // Per-SoC LiteRT Stable Diffusion builds (Google Tensor TPU)
        "litert_npu" -> true
        else -> false
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelDownloadScreen(
    onNavigateBack: () -> Unit = {},
    viewModel: ModelDownloadViewModel? = null,
    initialCategory: DownloadCategory? = null
) {
    val context = LocalContext.current
    val activity = context as ComponentActivity

    // Use activity-scoped ViewModel to ensure downloads persist across navigation
    val downloadViewModel = viewModel ?: ViewModelProvider(
        activity,
        ViewModelProvider.AndroidViewModelFactory.getInstance(activity.application)
    )[ModelDownloadViewModel::class.java]
    
    val models by downloadViewModel.models.collectAsState()
    val imageGenerationModels = models.filter {
        it.category == "image_generation" || it.category == "qnn_npu" || it.category == "mnn_cpu"
    }
    val imageGenGrouped = imageGenerationModels.groupBy { it.name.substringBefore("(").trim() }
    val imageUpscaleModels = models.filter { it.category == "image_upscale" }
    val imageUpscaleGrouped = imageUpscaleModels.groupBy { it.name.substringBefore("(").trim() }

    var showImportDialog by remember { mutableStateOf(false) }
    var errorDialogInfo by remember { mutableStateOf<Pair<String, String>?>(null) }
    val tabs = listOf(
        DownloadCategory.IMAGE_GENERATION,
        DownloadCategory.IMAGE_UPSCALE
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
            )
        },
        floatingActionButton = {
            FloatingActionButton(
                onClick = { showImportDialog = true },
                containerColor = MaterialTheme.colorScheme.primary,
                contentColor = MaterialTheme.colorScheme.onPrimary
            ) {
                Icon(
                    imageVector = Icons.Default.Add,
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
                        DownloadCategory.IMAGE_GENERATION -> stringResource(R.string.image_generation_models)
                        DownloadCategory.IMAGE_UPSCALE -> stringResource(R.string.image_upscale_models_title)
                    }
                    val count = when (category) {
                        DownloadCategory.IMAGE_GENERATION -> imageGenerationModels.size
                        DownloadCategory.IMAGE_UPSCALE -> imageUpscaleModels.size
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
                }
                
                item {
                    Spacer(modifier = Modifier.height(80.dp))
                }
            }
        }
        
        // Import External Model Dialog
        if (showImportDialog) {
            ImportExternalModelDialog(
                onDismiss = { showImportDialog = false },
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
                val secondaryColor = MaterialTheme.colorScheme.secondary
                val primaryColor = MaterialTheme.colorScheme.primary
                val variantLabel = variants.size.toString() + " " +
                    if (variants.size > 1) stringResource(R.string.variants) else stringResource(R.string.variant)
                val badges = buildList<Triple<ImageVector, String, Color>> {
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
                variants.forEach { model ->
                    ModelVariantItem(
                        model = model,
                        context = context,
                        onDownload = { onDownload(it) },
                        onCancel = { viewModel.cancelDownload(it) },
                        onPause = { viewModel.pauseDownload(it) },
                        onResume = { viewModel.resumeDownload(it) },
                        onDelete = { viewModel.deleteModel(it) }
                    )
                }
            }
        }
    }
}

@Composable
private fun ModelVariantItem(
    model: LLMModel,
    context: Context,
    onDownload: (LLMModel) -> Unit,
    onCancel: (LLMModel) -> Unit,
    onPause: (LLMModel) -> Unit,
    onResume: (LLMModel) -> Unit,
    onDelete: (LLMModel) -> Unit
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
                        text = getModelDisplayName(model),
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Medium,
                        color = MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.weight(1f, fill = false)
                    )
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
                    label = formatFileSize(model.sizeBytes),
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

private fun resolveLocalModelFiles(model: LLMModel, context: Context): List<File> {
    val files = mutableListOf<File>()
    val modelsDir = File(context.filesDir, "models")
    val sdModelsDir = File(context.filesDir, "sd_models")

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

private fun getModelDisplayName(model: LLMModel): String {
    // The part in parentheses of the model name, like "NPU Snapdragon"
    return model.name.substringAfter("(").substringBefore(")")
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
internal fun ImportExternalModelDialog(
    onDismiss: () -> Unit
) {
    val context = LocalContext.current
    var modelName by remember { mutableStateOf("") }
    var selectedFileUri by remember { mutableStateOf<Uri?>(null) }
    var selectedFileName by remember { mutableStateOf("") }
    // Image generation files (checkpoints, LoRAs, encoders, prompt lists) import into ImageExtrasStore instead.
    var imageKind by remember { mutableStateOf(ImageExtrasStore.modelKinds.first()) }
    var importingImageFile by remember { mutableStateOf(false) }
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
            val allowedExtensions = ImageExtrasStore.extensions(imageKind)
            if (fileExtension !in allowedExtensions) {
                showError = true
                errorMessage = context.getString(R.string.unsupported_file_format)
                return@let
            }
            
            selectedFileUri = it
            if (modelName.isBlank()) modelName = fileName.substringBeforeLast('.')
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
                // Up to 65% of the screen height (was a fixed 400 dp, which cut off the last option on tablets).
                val maxListHeight = (LocalConfiguration.current.screenHeightDp * 0.65f).dp
                LazyColumn(
                    verticalArrangement = Arrangement.spacedBy(16.dp),
                    modifier = Modifier
                        .heightIn(max = maxListHeight)
                        .clickable { keyboardController?.hide() }
                ) {
                // Format first, as chips that all show at once: it decides what the rest of the dialog asks for.
                item {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text(
                            text = stringResource(R.string.model_format),
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            // Only imports that run on their own; add-ons (LoRA, encoders, prompt
                            // lists) are added in Image Generator, next to the checkpoint they modify.
                            ImageExtrasStore.modelKinds.forEach { kind ->
                                FilterChip(
                                    selected = imageKind == kind,
                                    onClick = {
                                        imageKind = kind
                                        selectedFileUri = null
                                        selectedFileName = ""
                                    },
                                    label = { Text(imageExtraLabel(kind)) }
                                )
                            }
                        }
                    }
                }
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

                item {
                    Text(
                        text = stringResource(R.string.image_extras_android_help),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.fillMaxWidth()
                    )
                }
            }
        },
        confirmButton = {
            Button(
                onClick = {
                    val uri = selectedFileUri ?: return@Button
                    importingImageFile = true
                    coroutineScope.launch {
                        try {
                            val store = ImageExtrasStore(context)
                            store.add(withContext(Dispatchers.IO) { store.importFile(uri, imageKind, modelName) })
                            onDismiss()
                        } catch (e: Exception) {
                            Log.w("ModelImport", "Image file import failed: ${e.message}")
                            showError = true
                            errorMessage = context.getString(R.string.image_extras_invalid)
                        } finally {
                            importingImageFile = false
                        }
                    }
                },
                enabled = !importingImageFile && modelName.isNotBlank() && selectedFileUri != null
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
            title = { Text(stringResource(R.string.error)) },
            text = { Text(errorMessage) },
            confirmButton = {
                TextButton(onClick = { showError = false }) {
                    Text(stringResource(android.R.string.ok))
                }
            }
        )
    }
}
