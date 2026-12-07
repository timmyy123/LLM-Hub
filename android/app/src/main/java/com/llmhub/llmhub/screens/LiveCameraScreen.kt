package com.llmhub.llmhub.screens

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.filled.Bolt
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Computer
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.filled.Cameraswitch
import androidx.compose.material.icons.filled.GetApp
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExposedDropdownMenuBox
import androidx.compose.material3.ExposedDropdownMenuDefaults
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.foundation.layout.widthIn
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.viewmodel.compose.viewModel
import com.llmhub.llmhub.R
import com.llmhub.llmhub.components.VoiceModeSelector
import com.llmhub.llmhub.components.ModelSelectorCard
import com.llmhub.llmhub.components.VoiceConversationControls
import com.llmhub.llmhub.components.VoiceConversationStage
import com.llmhub.llmhub.components.rememberHandsFreeVoice
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.debug.ScreenshotHooks
import com.llmhub.llmhub.inference.SpeechProjectorBackend
import com.llmhub.llmhub.viewmodels.LiveCameraViewModel
import java.util.concurrent.Executors
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext

/**
 * Live Camera: point the camera and talk. LFM3 Omni 2B sees the frames from each spoken turn and answers out loud.
 * The listening, turn taking, barge-in and pausing are VibeVoice's (rememberHandsFreeVoice).
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LiveCameraScreen(
    onNavigateBack: () -> Unit,
    onNavigateToModels: () -> Unit,
    viewModel: LiveCameraViewModel = viewModel()
) {
    val context = LocalContext.current
    val models by viewModel.models.collectAsState()
    val selectedModel by viewModel.selectedModel.collectAsState()
    val selectedBackend by viewModel.selectedBackend.collectAsState()
    val selectedNpuDeviceId by viewModel.selectedNpuDeviceId.collectAsState()
    val isLoadingModel by viewModel.isLoadingModel.collectAsState()
    val isModelLoaded by viewModel.isModelLoaded.collectAsState()
    val isResponding by viewModel.isResponding.collectAsState()
    val liveConversation by viewModel.liveConversation.collectAsState()
    val audioBackend by viewModel.audioBackend.collectAsState()
    val holdToTalk by viewModel.holdToTalk.collectAsState()
    val loadError by viewModel.loadError.collectAsState()
    val transcription by viewModel.transcription.collectAsState()
    val turns by viewModel.turns.collectAsState()
    val isSpeaking by viewModel.speechPlayer.isSpeaking.collectAsState()

    val snackbarHostState = remember { SnackbarHostState() }
    var showSettingsSheet by remember { mutableStateOf(false) }
    val settingsSheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    var useFrontCamera by remember { mutableStateOf(false) }
    var hasCameraPermission by remember {
        mutableStateOf(ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
    }
    val cameraPermissionLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        hasCameraPermission = granted
    }

    // Debug screenshot hooks: a still image instead of the camera, and a scripted turn (no auto re-record afterwards).
    val injectedFramePath = ScreenshotHooks.activeLiveCameraFramePath()
    val injectedFrame = remember(injectedFramePath) { injectedFramePath?.let { BitmapFactory.decodeFile(it) } }
    var isScriptedTurn by remember { mutableStateOf(false) }
    // Debug screenshot mock mode: the turn shown is the mock entry for the language the screen is drawn in.
    if (ScreenshotHooks.mockActive()) {
        val screenLanguage = ScreenshotHooks.screenLanguage()
        LaunchedEffect(screenLanguage) { viewModel.showScreenshotMock(screenLanguage) }
    }

    val voice = rememberHandsFreeVoice(viewModel, viewModel.speechPlayer, holdListening = showSettingsSheet || isScriptedTurn)
    LaunchedEffect(useFrontCamera) { viewModel.frontCamera = useFrontCamera }
    val orbState = voice.orbState(isResponding, isSpeaking)
    val replyText = turns.lastOrNull()?.assistantText.orEmpty()

    LaunchedEffect(loadError) {
        loadError?.let {
            snackbarHostState.showSnackbar(it)
            viewModel.clearError()
        }
    }
    LaunchedEffect(isModelLoaded) {
        if (isModelLoaded && !hasCameraPermission && injectedFrame == null) cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
    }
    DisposableEffect(Unit) {
        onDispose {
            viewModel.speechPlayer.stop()
            viewModel.unloadModel()
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                // Over the camera the bar is clear; a fade behind it keeps the title readable.
                colors = if (isModelLoaded) TopAppBarDefaults.topAppBarColors(containerColor = Color.Transparent)
                    else TopAppBarDefaults.topAppBarColors(),
                title = {
                    Text(
                        text = stringResource(R.string.feature_live_camera),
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
            val hasModel = models.isNotEmpty()
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .verticalScroll(rememberScrollState())
                    .padding(paddingValues)
                    .padding(32.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Icon(Icons.Default.PhotoCamera, contentDescription = null, modifier = Modifier.size(80.dp), tint = MaterialTheme.colorScheme.primary)
                Spacer(modifier = Modifier.height(24.dp))
                Text(
                    text = stringResource(if (hasModel) R.string.live_camera_load_model else R.string.download_models),
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                    textAlign = TextAlign.Center
                )
                Spacer(modifier = Modifier.height(12.dp))
                Text(
                    text = stringResource(if (hasModel) R.string.live_camera_load_model_desc else R.string.live_camera_requires_model),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center
                )
                Spacer(modifier = Modifier.height(32.dp))
                FilledTonalButton(
                    onClick = { if (hasModel) showSettingsSheet = true else onNavigateToModels() },
                    modifier = Modifier.fillMaxWidth(0.6f)
                ) {
                    Icon(if (hasModel) Icons.Default.Tune else Icons.Default.GetApp, contentDescription = null)
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(stringResource(if (hasModel) R.string.feature_settings_title else R.string.download_models))
                }
            }
        } else {
            // The camera fills the screen, under the clear top bar.
            Box(modifier = Modifier.fillMaxSize()) {
                if (injectedFrame != null || hasCameraPermission) {
                    if (injectedFrame != null) {
                        InjectedFrameFeed(frame = injectedFrame, viewModel = viewModel, modifier = Modifier.fillMaxSize())
                    } else {
                        CameraFeed(useFrontCamera = useFrontCamera, viewModel = viewModel, modifier = Modifier.fillMaxSize())
                    }
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(paddingValues.calculateTopPadding() + 48.dp)
                            .background(Brush.verticalGradient(listOf(Color.Black.copy(alpha = 0.55f), Color.Transparent)))
                    )
                } else {
                    Column(
                        modifier = Modifier.align(Alignment.TopCenter).padding(paddingValues).padding(32.dp),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Text(
                            text = stringResource(R.string.live_camera_permission),
                            style = MaterialTheme.typography.bodyLarge,
                            textAlign = TextAlign.Center
                        )
                        Spacer(modifier = Modifier.height(16.dp))
                        FilledTonalButton(onClick = { cameraPermissionLauncher.launch(Manifest.permission.CAMERA) }) {
                            Text(stringResource(R.string.live_camera_allow))
                        }
                    }
                }

                Column(
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth()
                        // No card around the orb: a fade at the bottom keeps its status and the reply readable.
                        .background(Brush.verticalGradient(listOf(Color.Transparent, Color.Black.copy(alpha = 0.7f))))
                        .padding(bottom = paddingValues.calculateBottomPadding())
                        .padding(12.dp)
                        .padding(horizontal = 16.dp, vertical = 16.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Box(modifier = Modifier.fillMaxWidth()) {
                    Column(
                        modifier = Modifier.fillMaxWidth().height(if (replyText.isBlank()) 230.dp else 360.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.Center
                    ) {
                        VoiceConversationStage(
                            state = voice,
                            voice = viewModel.speechPlayer,
                            orbState = orbState,
                            liveConversation = liveConversation,
                            transcription = transcription,
                            replyText = replyText,
                            orbSize = 132.dp,
                            orbTag = "live_camera_orb",
                            replyTag = "live_camera_reply",
                            onOrbTap = {
                                val scriptedTranscript = ScreenshotHooks.activeLiveCameraTranscript()
                                if (!voice.isChatActive && scriptedTranscript != null) {
                                    // Debug-only: skip recording and transcription, ask a fixed question once.
                                    voice.isChatActive = true
                                    isScriptedTurn = true
                                    viewModel.sendVoiceTurn(scriptedTranscript)
                                } else {
                                    if (!voice.isChatActive) isScriptedTurn = false
                                    voice.onOrbTap(isResponding, isSpeaking)
                                }
                            },
                            holdToTalk = holdToTalk,
                        )
                    }
                    // The camera switch sits beside the orb.
                    if (injectedFrame != null || hasCameraPermission) {
                        FilledTonalIconButton(
                            onClick = { useFrontCamera = !useFrontCamera },
                            modifier = Modifier
                                .align(if (replyText.isBlank()) Alignment.CenterEnd else Alignment.TopEnd)
                                .size(52.dp)
                                .testTag("live_camera_switch")
                        ) {
                            Icon(Icons.Default.Cameraswitch, contentDescription = stringResource(R.string.live_camera_switch))
                        }
                    }
                    }
                    if (voice.isChatActive) {
                        Spacer(modifier = Modifier.height(12.dp))
                        VoiceConversationControls(state = voice, tagPrefix = "live_camera")
                    }
                }
            }
        }
    }

    if (showSettingsSheet) {
        ModalBottomSheet(onDismissRequest = { showSettingsSheet = false }, sheetState = settingsSheetState) {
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
                    models = models,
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
                        viewModel.speechPlayer.stop()
                        viewModel.unloadModel()
                    },
                    llmModelLabel = stringResource(R.string.llm_model),
                    backendLabel = stringResource(R.string.llm_model_backend),
                    configScope = com.llmhub.llmhub.data.ConfigScope.LIVE_CAMERA,
                    backendExtraContent = {
                        selectedModel?.let { model ->
                            AudioBackendSelector(model = model, selected = audioBackend, onSelected = viewModel::selectAudioBackend)
                        }
                    },
                )
                VoiceModeSelector(liveConversation, holdToTalk, viewModel::setConversationMode, tagPrefix = "live_camera")
                com.llmhub.llmhub.components.VoiceSensitivitySliders(viewModel, liveConversation, holdToTalk, tagPrefix = "live_camera")
            }
        }
    }
}

/**
 * Where the model's speech projector runs (it sees the frames, hears the user and makes the voice), apart from the
 * model's own backend: the CPU (default), the GPU on Exynos, or the Hexagon NPU on Snapdragon.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun AudioBackendSelector(
    model: com.llmhub.llmhub.data.LLMModel,
    selected: SpeechProjectorBackend,
    onSelected: (SpeechProjectorBackend) -> Unit,
    tagPrefix: String = "live_camera",
) {
    // GPU on Exynos only (Vulkan on its Xclipse GPU). BrowserStack, 2026-12-07: the Galaxy S26 (Exynos 2600) spoke at
    // 1.08x real time with the model and audio on the GPU and the S24 (Exynos 2400) at 0.64x, against 0.12x to 0.47x on
    // the CPU. Elsewhere the GPU was slower than the CPU: Adreno OpenCL on the Tab S9+ (~800 ms per voice step against
    // ~80 ms), Mali Vulkan on the Tab S11 and Pixel 9 (0.06x to 0.16x).
    val options = buildList {
        add(SpeechProjectorBackend.CPU)
        if (DeviceInfo.isExynos() && DeviceInfo.offersGpu(model)) add(SpeechProjectorBackend.GPU)
        if (DeviceInfo.isLlamaCppHexagonSupported()) add(SpeechProjectorBackend.NPU)
    }
    val shown = if (selected in options) selected else SpeechProjectorBackend.CPU
    var expanded by remember { mutableStateOf(false) }
    @Composable
    fun label(backend: SpeechProjectorBackend) = stringResource(
        when (backend) {
            SpeechProjectorBackend.CPU -> R.string.backend_cpu
            SpeechProjectorBackend.GPU -> R.string.backend_gpu
            SpeechProjectorBackend.NPU -> R.string.backend_npu
        }
    )
    fun icon(backend: SpeechProjectorBackend) = when (backend) {
        SpeechProjectorBackend.CPU -> Icons.Default.Computer
        SpeechProjectorBackend.GPU -> Icons.Default.Speed
        SpeechProjectorBackend.NPU -> Icons.Default.Bolt
    }
    ExposedDropdownMenuBox(
        expanded = expanded,
        onExpandedChange = { expanded = !expanded },
        modifier = Modifier.testTag("${tagPrefix}_audio_backend"),
    ) {
        OutlinedTextField(
            value = label(shown),
            onValueChange = {},
            readOnly = true,
            label = { Text(stringResource(R.string.live_camera_audio_backend)) },
            leadingIcon = { Icon(icon(shown), contentDescription = null) },
            trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = expanded) },
            modifier = Modifier.fillMaxWidth().menuAnchor(),
            colors = ExposedDropdownMenuDefaults.outlinedTextFieldColors(),
            shape = RoundedCornerShape(16.dp),
        )
        ExposedDropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            options.forEach { backend ->
                DropdownMenuItem(
                    text = { Text(label(backend)) },
                    onClick = { onSelected(backend); expanded = false },
                    leadingIcon = { Icon(icon(backend), contentDescription = null) },
                    trailingIcon = {
                        if (backend == shown) Icon(Icons.Default.CheckCircle, null, tint = MaterialTheme.colorScheme.primary)
                    },
                    modifier = Modifier.testTag("${tagPrefix}_audio_backend_${backend.name.lowercase()}"),
                )
            }
        }
    }
}

/**
 * Debug screenshot hook only (ScreenshotHooks.liveCameraFramePath): a still image shown in place of the camera and
 * handed to the model as the camera's frames, at the camera's rate.
 */
@Composable
private fun InjectedFrameFeed(frame: Bitmap, viewModel: LiveCameraViewModel, modifier: Modifier) {
    // Mock mode (ScreenshotHooks.mockDir) shows the image only: no model takes frames.
    if (!ScreenshotHooks.mockActive()) LaunchedEffect(frame) {
        while (true) {
            if (viewModel.wantsFrame()) withContext(Dispatchers.Default) { viewModel.onCameraFrame(frame) }
            delay(250)
        }
    }
    Image(bitmap = frame.asImageBitmap(), contentDescription = null, contentScale = ContentScale.Crop, modifier = modifier)
}

/** The camera preview, with frames handed to the model at 2 per second (upright, see LiveCameraViewModel). */
@Composable
private fun CameraFeed(useFrontCamera: Boolean, viewModel: LiveCameraViewModel, modifier: Modifier) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val previewView = remember { PreviewView(context).apply { scaleType = PreviewView.ScaleType.FILL_CENTER } }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }

    DisposableEffect(useFrontCamera, lifecycleOwner) {
        val providerFuture = ProcessCameraProvider.getInstance(context)
        var provider: ProcessCameraProvider? = null
        providerFuture.addListener({
            val cameraProvider = providerFuture.get()
            provider = cameraProvider
            val preview = Preview.Builder().build().also { it.surfaceProvider = previewView.surfaceProvider }
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(analysisExecutor) { image ->
                try {
                    if (viewModel.wantsFrame()) {
                        val bitmap = image.toBitmap()
                        val degrees = image.imageInfo.rotationDegrees
                        val upright = if (degrees != 0) {
                            Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, Matrix().apply { postRotate(degrees.toFloat()) }, true)
                                .also { bitmap.recycle() }
                        } else bitmap
                        viewModel.onCameraFrame(upright)
                        upright.recycle()
                    }
                } catch (e: Exception) {
                    android.util.Log.w("LiveCameraScreen", "Frame skipped: ${e.message}")
                } finally {
                    image.close()
                }
            }
            val selector = if (useFrontCamera) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(lifecycleOwner, selector, preview, analysis)
            } catch (e: Exception) {
                android.util.Log.e("LiveCameraScreen", "Camera did not start", e)
            }
        }, ContextCompat.getMainExecutor(context))
        onDispose { provider?.unbindAll() }
    }
    DisposableEffect(Unit) { onDispose { analysisExecutor.shutdown() } }

    AndroidView(factory = { previewView }, modifier = modifier.testTag("live_camera_preview"))
}
