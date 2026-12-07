package com.llmhub.llmhub.screens

import android.graphics.Bitmap
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.llmhub.llmhub.R
import com.llmhub.llmhub.components.ModelSelectorCard
import com.llmhub.llmhub.inference.LlmBackend
import com.llmhub.llmhub.viewmodels.BgRemovalStatus
import com.llmhub.llmhub.viewmodels.BgRemovalViewModel
import kotlinx.coroutines.launch
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Background Remover: pick a photo, cut out its subject on the device with ormbg, compare, save or share the PNG.
 * Leaving the screen stops a running removal and closes the model.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun BgRemovalScreen(
    onNavigateBack: () -> Unit,
    onNavigateToModels: () -> Unit,
    viewModel: BgRemovalViewModel = viewModel()
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val snackbarHostState = remember { SnackbarHostState() }
    val status by viewModel.status.collectAsState()
    val onCpu by viewModel.onCpu.collectAsState()
    val busy = status != BgRemovalStatus.Idle
    val photo = viewModel.photo
    val cutout = viewModel.cutout
    var showSettingsSheet by remember { mutableStateOf(false) }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        uri?.let { viewModel.loadPhoto(it) }
    }
    fun pickPhoto() {
        if (!busy) picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
    }

    // Re-check the downloaded models when the screen comes back (e.g. from the download screen).
    val lifecycleOwner = androidx.lifecycle.compose.LocalLifecycleOwner.current
    DisposableEffect(lifecycleOwner) {
        val observer = androidx.lifecycle.LifecycleEventObserver { _, event ->
            if (event == androidx.lifecycle.Lifecycle.Event.ON_RESUME) viewModel.refreshInstalled()
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }
    // Leaving the screen stops a running removal and closes the model.
    DisposableEffect(Unit) {
        onDispose { viewModel.release() }
    }
    LaunchedEffect(viewModel) {
        viewModel.messages.collect { snackbarHostState.showSnackbar(it) }
    }

    // Settings sheet: the same model and backend selector as the other features (GPU or CPU, no NPU).
    if (showSettingsSheet) {
        ModalBottomSheet(
            onDismissRequest = { showSettingsSheet = false },
            sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp)
                    .verticalScroll(rememberScrollState())
            ) {
                Text(
                    text = stringResource(R.string.feature_settings_title),
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.padding(bottom = 16.dp)
                )
                ModelSelectorCard(
                    models = viewModel.installedModels,
                    selectedModel = viewModel.selectedModel,
                    selectedBackend = if (viewModel.useGpu) LlmBackend.GPU else LlmBackend.CPU,
                    selectedNpuDeviceId = null,
                    onModelSelected = viewModel::selectModel,
                    onBackendSelected = { backend, _ -> viewModel.selectBackend(backend == LlmBackend.GPU) },
                    onLoadModel = viewModel::loadModel,
                    isLoading = viewModel.isLoadingModel,
                    isModelLoaded = viewModel.isModelLoaded,
                    onUnloadModel = viewModel::unloadModel,
                    filterMultimodalOnly = false
                )
                Spacer(modifier = Modifier.height(24.dp))
            }
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(stringResource(R.string.feature_bg_removal), fontWeight = FontWeight.Bold) },
                navigationIcon = {
                    IconButton(onClick = onNavigateBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = stringResource(R.string.back))
                    }
                },
                actions = {
                    IconButton(onClick = { showSettingsSheet = true }) {
                        Icon(Icons.Default.Tune, contentDescription = stringResource(R.string.feature_settings_title))
                    }
                }
            )
        },
        bottomBar = {
            if (viewModel.installedChecked && viewModel.installed.isNotEmpty()) {
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shadowElevation = 8.dp,
                    color = MaterialTheme.colorScheme.surface
                ) {
                    FilledTonalButton(
                        onClick = viewModel::removeBackground,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(16.dp),
                        shape = RoundedCornerShape(12.dp),
                        enabled = photo != null && !busy && !viewModel.isLoadingModel
                    ) {
                        when {
                            // No spinner while a model loads: animating then can cause an ANR on the GPU (as in the other features).
                            viewModel.isLoadingModel || status == BgRemovalStatus.Loading -> Text(stringResource(R.string.model_loading))
                            status == BgRemovalStatus.Removing -> {
                                CircularProgressIndicator(modifier = Modifier.size(22.dp), strokeWidth = 2.5.dp)
                                Spacer(modifier = Modifier.width(10.dp))
                                Text(stringResource(R.string.bg_removal_removing))
                            }
                            else -> Text(stringResource(R.string.bg_removal_remove))
                        }
                    }
                }
            }
        },
        snackbarHost = { SnackbarHost(snackbarHostState) }
    ) { paddingValues ->
        when {
            !viewModel.installedChecked -> Box(Modifier.fillMaxSize().padding(paddingValues))

            // Gate: no background removal model downloaded yet.
            viewModel.installed.isEmpty() -> {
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
                        imageVector = Icons.Default.ContentCut,
                        contentDescription = null,
                        modifier = Modifier.size(80.dp),
                        tint = MaterialTheme.colorScheme.primary
                    )
                    Spacer(modifier = Modifier.height(24.dp))
                    Text(
                        text = stringResource(R.string.bg_removal_download_model),
                        style = MaterialTheme.typography.titleLarge,
                        fontWeight = FontWeight.Bold,
                        textAlign = TextAlign.Center
                    )
                    Spacer(modifier = Modifier.height(12.dp))
                    Text(
                        text = stringResource(R.string.bg_removal_download_model_desc),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        textAlign = TextAlign.Center
                    )
                    Spacer(modifier = Modifier.height(32.dp))
                    FilledTonalButton(
                        onClick = onNavigateToModels,
                        modifier = Modifier.fillMaxWidth(0.6f)
                    ) {
                        Icon(Icons.Default.GetApp, contentDescription = null)
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(stringResource(R.string.download_models_title))
                    }
                }
            }

            else -> {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(paddingValues)
                        .padding(horizontal = 16.dp, vertical = 8.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    var showBefore by remember { mutableStateOf(false) }
                    Card(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth(),
                        shape = RoundedCornerShape(16.dp)
                    ) {
                        if (photo == null) {
                            Box(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .clickable(enabled = !viewModel.isLoadingPhoto) { pickPhoto() },
                                contentAlignment = Alignment.Center
                            ) {
                                if (viewModel.isLoadingPhoto) {
                                    CircularProgressIndicator()
                                } else {
                                    Column(
                                        horizontalAlignment = Alignment.CenterHorizontally,
                                        verticalArrangement = Arrangement.spacedBy(8.dp)
                                    ) {
                                        Icon(
                                            Icons.Default.AddPhotoAlternate,
                                            contentDescription = null,
                                            modifier = Modifier.size(40.dp),
                                            tint = MaterialTheme.colorScheme.onSurfaceVariant
                                        )
                                        Text(
                                            text = stringResource(R.string.image_inpainting_pick_photo),
                                            style = MaterialTheme.typography.bodyMedium,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant
                                        )
                                    }
                                }
                            }
                        } else {
                            Box(Modifier.fillMaxSize()) {
                                val shown = if (showBefore || cutout == null) photo else cutout
                                FittedImage(
                                    bitmap = shown,
                                    checkerboard = cutout != null && !showBefore,
                                    modifier = Modifier.fillMaxSize()
                                )
                                if (showBefore) {
                                    Surface(
                                        modifier = Modifier.align(Alignment.TopStart).padding(8.dp),
                                        shape = RoundedCornerShape(8.dp),
                                        color = MaterialTheme.colorScheme.surface.copy(alpha = 0.85f)
                                    ) {
                                        Text(
                                            text = stringResource(R.string.image_inpainting_before),
                                            style = MaterialTheme.typography.labelMedium,
                                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                                        )
                                    }
                                }
                                if (cutout != null && !busy) {
                                    Surface(
                                        modifier = Modifier
                                            .align(Alignment.TopEnd)
                                            .padding(8.dp)
                                            .size(44.dp)
                                            .clip(CircleShape)
                                            .pointerInput(Unit) {
                                                detectTapGestures(onPress = {
                                                    showBefore = true
                                                    try {
                                                        tryAwaitRelease()
                                                    } finally {
                                                        showBefore = false
                                                    }
                                                })
                                            },
                                        shape = CircleShape,
                                        color = MaterialTheme.colorScheme.surface.copy(alpha = 0.85f)
                                    ) {
                                        Box(contentAlignment = Alignment.Center) {
                                            Icon(
                                                Icons.Default.Compare,
                                                contentDescription = stringResource(R.string.image_inpainting_compare),
                                                tint = MaterialTheme.colorScheme.onSurface
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (photo != null) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = if (busy && onCpu) stringResource(R.string.image_inpainting_cpu_note) else stringResource(R.string.bg_removal_hint),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.weight(1f)
                            )
                            IconButton(onClick = { pickPhoto() }, enabled = !busy) {
                                Icon(Icons.Default.PhotoLibrary, contentDescription = stringResource(R.string.image_inpainting_change_photo))
                            }
                        }
                    }

                    if (cutout != null) {
                        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                            OutlinedButton(
                                onClick = viewModel::saveToGallery,
                                enabled = !busy,
                                modifier = Modifier.weight(1f)
                            ) {
                                Icon(Icons.Default.SaveAlt, contentDescription = null)
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(stringResource(R.string.image_inpainting_save))
                            }
                            val shareFailed = stringResource(R.string.image_inpainting_share_failed)
                            OutlinedButton(
                                onClick = {
                                    scope.launch {
                                        val intent = viewModel.shareIntent()
                                        if (intent != null) {
                                            runCatching { context.startActivity(intent) }
                                                .onFailure { snackbarHostState.showSnackbar(shareFailed) }
                                        } else {
                                            snackbarHostState.showSnackbar(shareFailed)
                                        }
                                    }
                                },
                                enabled = !busy,
                                modifier = Modifier.weight(1f)
                            ) {
                                Icon(Icons.Default.Share, contentDescription = null)
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(stringResource(R.string.image_inpainting_share))
                            }
                        }
                    }
                }
            }
        }
    }
}

/** [bitmap] fitted into the box, over a checkerboard where the image is transparent when [checkerboard] is set. */
@Composable
private fun FittedImage(bitmap: Bitmap, checkerboard: Boolean, modifier: Modifier = Modifier) {
    val image = remember(bitmap) { bitmap.asImageBitmap() }
    val cellPx = with(LocalDensity.current) { 10.dp.toPx() }
    val light = Color(0xFFEDEDED)
    val dark = Color(0xFFC9C9C9)
    Canvas(modifier) {
        val fit = min(size.width / bitmap.width, size.height / bitmap.height)
        val w = bitmap.width * fit
        val h = bitmap.height * fit
        val left = (size.width - w) / 2f
        val top = (size.height - h) / 2f
        if (checkerboard) {
            clipRect(left, top, left + w, top + h) {
                drawRect(light, topLeft = Offset(left, top), size = Size(w, h))
                val cols = (w / cellPx).toInt() + 1
                val rows = (h / cellPx).toInt() + 1
                for (r in 0 until rows) for (c in 0 until cols) {
                    if ((r + c) % 2 == 1) drawRect(dark, topLeft = Offset(left + c * cellPx, top + r * cellPx), size = Size(cellPx, cellPx))
                }
            }
        }
        drawImage(
            image = image,
            dstOffset = IntOffset(left.roundToInt(), top.roundToInt()),
            dstSize = IntSize(w.roundToInt(), h.roundToInt()),
            filterQuality = FilterQuality.Medium
        )
    }
}
