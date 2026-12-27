package com.llmhub.llmhub.components


import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.llmhub.llmhub.inference.LlmBackend
import com.llmhub.llmhub.data.defaultLlmBackend
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.isGemma4GgufThinking
import com.llmhub.llmhub.data.isInkling2
import com.llmhub.llmhub.data.GgufLayerLimits
import com.llmhub.llmhub.data.isLfm3Speech
import com.llmhub.llmhub.data.isMistral5Nano
import com.llmhub.llmhub.data.ModelConfig
import com.llmhub.llmhub.data.ModelPreferences
import com.llmhub.llmhub.data.hasDownloadedVisionProjector
import com.llmhub.llmhub.data.requiresExternalVisionProjector
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Bottom sheet for AI Chat settings - combines model selection with model configs
 * Similar to other feature screens (Writing Aid, Scam Detector, etc.)
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatSettingsSheet(
    availableModels: List<LLMModel>,
    initialSelectedModel: LLMModel?,
    initialSelectedBackend: LlmBackend?,
    initialSelectedNpuDeviceId: String?,
    currentlyLoadedModel: LLMModel?,
    isLoadingModel: Boolean,
    onModelSelected: (LLMModel) -> Unit,
    onBackendSelected: (LlmBackend, String?) -> Unit,
    onLoadModel: (model: LLMModel, maxTokens: Int, topK: Int, topP: Float, temperature: Float, backend: LlmBackend?, deviceId: String?, disableVision: Boolean, disableAudio: Boolean, nGpuLayers: Int, enableThinking: Boolean, contextWindow: Int, enableAgentTools: Boolean) -> Unit,
    onUnloadModel: () -> Unit,
    onDismiss: () -> Unit
) {
    val context = LocalContext.current
    val focusManager = LocalFocusManager.current
    val scope = rememberCoroutineScope()
    val modelPrefs = ModelPreferences(context)
    
    var showModelMenu by remember { mutableStateOf(false) }
    var showBackendMenu by remember { mutableStateOf(false) }
    
    // Selected model state (use initial value from ViewModel)
    var selectedModel by remember { 
        // A model that is no longer downloaded (deleted since it was picked) is not offered as the selection.
        mutableStateOf(initialSelectedModel?.takeIf { picked -> availableModels.any { it.name == picked.name } }
            ?: currentlyLoadedModel ?: availableModels.firstOrNull()) 
    }
    
    // Model-specific configurations
    var ggufContextLimit by remember { mutableStateOf<Int?>(null) }
    val baseMaxTokensCap = (ggufContextLimit
        ?: selectedModel?.let { it.contextWindowSize }
        ?: 2048).coerceAtLeast(1)


    
    // Gemma-3n detection (used for modality toggles)
    val isGemma3nModel = remember(selectedModel) {
        selectedModel?.name?.contains("Gemma-3n", ignoreCase = true) == true
    }

    // Gemma-4 with LiteRT-LM: enables agent tools toggle
    val isGemma4Model = remember(selectedModel) {
        selectedModel?.name?.contains("Gemma-4", ignoreCase = true) == true &&
            selectedModel?.modelFormat == "litertlm"
    }

    val isLiteRtLm = remember(selectedModel) { selectedModel?.modelFormat == "litertlm" }
    // Gemini Nano (ML Kit Prompt API): AICore fixes the context window, the API has no top P, and temperature runs 0 to 1.
    val isGeminiNano = remember(selectedModel) { com.llmhub.llmhub.data.GeminiNano.isGeminiNano(selectedModel) }
    
    // Phi-4 Mini detection
    val isPhi4Mini = remember(selectedModel) {
        selectedModel?.name?.contains("Phi-4 Mini", ignoreCase = true) == true
    }
    
    // Allow accelerator selection for any model that declares GPU support
    val canSelectAccelerator = remember(selectedModel) {
        com.llmhub.llmhub.data.DeviceInfo.offersGpu(selectedModel)
    }
    
    val isGemma4_12B = remember(selectedModel) {
        selectedModel?.modelFormat == "litertlm" &&
            (selectedModel?.name?.contains("Gemma-4 12B", ignoreCase = true) == true ||
                selectedModel?.name?.contains("Gemma 4 12B", ignoreCase = true) == true)
    }
    
    val showBackendSelection = remember(selectedModel, canSelectAccelerator, isGemma4_12B) {
        canSelectAccelerator && !isGemma4_12B
    }
    
    val defaultUseGpu = remember(selectedModel, isGemma4_12B) { 
        if (isPhi4Mini) false else selectedModel?.defaultLlmBackend() == LlmBackend.GPU
    }
    val canUseNpuForSelectedModel by remember(selectedModel, isPhi4Mini) {
        derivedStateOf {
            selectedModel?.supportsGpu == true &&
                !isPhi4Mini &&
                selectedModel?.modelFormat == "gguf" &&
                selectedModel?.isInkling2() != true && // no NPU path for Inkling 2 (see LlamaCppInferenceService)
                com.llmhub.llmhub.data.DeviceInfo.isLlamaCppHexagonSupported()
        }
    }
    
    // Config state
    var contextWindowValue by remember { mutableStateOf(minOf(4096, baseMaxTokensCap)) }
    var contextWindowText by remember { mutableStateOf(minOf(4096, baseMaxTokensCap).toString()) }
    var maxTokensValue by remember { mutableStateOf(minOf(4096, baseMaxTokensCap)) }
    var maxTokensText by remember { mutableStateOf(minOf(4096, baseMaxTokensCap).toString()) }
    var topK by remember { mutableStateOf(64) }
    var topP by remember { mutableStateOf(0.95f) }
    var temperature by remember { mutableStateOf(1.0f) }
    // Initialize useGpu from initial backend passed in
    var useGpu by remember { 
        mutableStateOf(
            when (initialSelectedBackend) {
                LlmBackend.GPU -> true
                LlmBackend.CPU -> false
                else -> defaultUseGpu
            }
        )
    }

    var useNpu by remember {
        mutableStateOf(
            initialSelectedNpuDeviceId != null
        )
    }
    var gpuLayers by remember { mutableStateOf(999) }
    var gpuLayerLimit by remember { mutableIntStateOf(GgufLayerLimits.UNKNOWN) }

    var disableVision by remember { mutableStateOf(isGemma3nModel) }
    var disableAudio by remember { mutableStateOf(isGemma3nModel) }

    // A normal NPU load of a model over the NPU budget (with its projector and the chosen context's cache) takes at most the
    // layers that fit the NPU's budget (GgufLayerLimits.NpuBudget); the slider's full position is that count while
    // the NPU is chosen, so it moves with the context size.
    var npuLoadSize by remember(selectedModel?.name) { mutableStateOf<GgufLayerLimits.NpuLoadSize?>(null) }
    LaunchedEffect(selectedModel?.name, disableVision, disableAudio) {
        val model = selectedModel
        npuLoadSize = if (model == null || model.modelFormat != "gguf") null else withContext(Dispatchers.IO) {
            GgufLayerLimits.npuLoadSize(context, model, withProjector = (model.supportsVision && !disableVision) ||
                (model.isLfm3Speech() && !disableAudio))
        }
    }
    val layerMax = if (useNpu) npuLoadSize?.layerCap(gpuLayerLimit, contextWindowValue) ?: gpuLayerLimit else gpuLayerLimit
    // The layer count the NPU's cap lowered: it comes back as far as it fits with a smaller context or on another backend.
    var layersBeforeNpuCap by remember { mutableStateOf<Int?>(null) }
    // The model whose saved values the controls show: the config card is rebuilt when it changes, so switches and
    // sliders appear in the new model's position instead of sliding there from the previous model's.
    var appliedModelName by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(layerMax, appliedModelName) {
        val wanted = layersBeforeNpuCap ?: gpuLayers
        gpuLayers = minOf(wanted, layerMax)
        layersBeforeNpuCap = wanted.takeIf { it > layerMax }
    }
    var enableThinking by remember { mutableStateOf(true) }
    var thinkingEffort by remember { mutableFloatStateOf(com.llmhub.llmhub.data.INKLING_DEFAULT_EFFORT) }
    var agentToolsEnabled by remember { mutableStateOf(true) }
    // MTP (LiteRT-LM speculative decoding): shown only when the model's file has an MTP drafter.
    var mtpEnabled by remember { mutableStateOf(false) }
    // Keyed on the model: a previous model's MTP drafter must not show the switch for a GGUF or other model.
    var mtpAvailable by remember { mutableStateOf(false) }
    var isMoeModel by remember { mutableStateOf(false) }
    var flashStreaming by remember { mutableStateOf(true) }
    var expertsNotOnNpu by remember { mutableStateOf(false) }
    var systemPromptText by remember { mutableStateOf("") }

    val selectedModelSupportsVisionInput by remember(selectedModel, context) {
        derivedStateOf {
            selectedModel?.let { model ->
                model.supportsVision &&
                    (!model.requiresExternalVisionProjector() || model.hasDownloadedVisionProjector(context))
            } == true
        }
    }
    // The same projector check as vision: LFM3 Audio / Omni hear through their projector.
    val selectedModelSupportsAudioInput by remember(selectedModel, context) {
        derivedStateOf {
            selectedModel?.let { model ->
                model.supportsAudio &&
                    (!model.requiresExternalVisionProjector() || model.hasDownloadedVisionProjector(context))
            } == true
        }
    }

    val isThinkingOrHarmonyModel by remember(selectedModel) {
        derivedStateOf {
            selectedModel?.let { model ->
                model.supportsThinking ||
                model.name.contains("Thinking", ignoreCase = true) ||
                model.name.contains("Reasoning", ignoreCase = true) ||
                model.name.contains("gpt-oss", ignoreCase = true) ||
                model.name.contains("gpt_oss", ignoreCase = true) ||
                (model.name.contains("Gemma-4", ignoreCase = true) && model.modelFormat == "litertlm") ||
                model.isGemma4GgufThinking()
            } == true
        }
    }

    // A model's values, applied in one go: from the tap that picks it when everything is cached (no frame of the
    // previous model's switches), otherwise once the reads below finish.
    fun applyModelValues(
        model: LLMModel,
        savedConfig: Result<ModelConfig?>,
        layers: Int?,
        fileContext: Int?,
        moe: Boolean,
        mtp: Boolean,
        experts: Boolean,
    ) {
        val visionInput = model.supportsVision &&
            (!model.requiresExternalVisionProjector() || model.hasDownloadedVisionProjector(context))
        isMoeModel = moe
        mtpAvailable = mtp
        gpuLayerLimit = layers ?: GgufLayerLimits.UNKNOWN
        layersBeforeNpuCap = null
        ggufContextLimit = fileContext
        val newBaseCap = (fileContext ?: model.contextWindowSize).coerceAtLeast(1)
        val newIsGemma3n = model.name.contains("Gemma-3n", ignoreCase = true)
        val newIsPhi4Mini = model.name.contains("Phi-4 Mini", ignoreCase = true)
        val newIsGemma4_12B = model.modelFormat == "litertlm" && (model.name.contains("Gemma-4 12B", ignoreCase = true) || model.name.contains("Gemma 4 12B", ignoreCase = true))
        val newIsGemma4Small = model.modelFormat == "litertlm" && model.name.contains("Gemma-4", ignoreCase = true) && !newIsGemma4_12B
        val newDefaultUseGpu = if (newIsPhi4Mini) false else model.defaultLlmBackend() == LlmBackend.GPU
        
        try {
            val saved = savedConfig.getOrThrow()
            if (saved != null) {
                // Restore saved context window
                val savedCtxWindow = if (saved.contextWindow > 0) saved.contextWindow.coerceIn(1, newBaseCap) else minOf(4096, newBaseCap)
                contextWindowValue = savedCtxWindow
                contextWindowText = savedCtxWindow.toString()
                // Clamp saved max tokens to context window
                maxTokensValue = saved.maxTokens.coerceIn(1, savedCtxWindow)
                maxTokensText = maxTokensValue.toString()
                topK = saved.topK
                topP = saved.topP
                temperature = saved.temperature
                useGpu = if (newIsGemma4_12B) true else when (saved.backend) {
                    "GPU" -> true
                    "CPU" -> false
                    else -> newDefaultUseGpu
                }
                useNpu = !newIsGemma4_12B && saved.backend == "GPU" && saved.deviceId == "dev0"
                disableVision = saved.disableVision || !visionInput
                disableAudio = saved.disableAudio
                gpuLayers = saved.nGpuLayers.coerceIn(0, gpuLayerLimit)
                // Gemma-4 12B with agent tools always thinks (a saved tools-on, thinking-off setting fails in LiteRT-LM).
                enableThinking = saved.enableThinking || (newIsGemma4_12B && saved.agentToolsEnabled)
                thinkingEffort = saved.thinkingEffort
                agentToolsEnabled = saved.agentToolsEnabled
                mtpEnabled = saved.mtpEnabled ?: com.llmhub.llmhub.data.ModelData.defaultMtpEnabled(model)
                flashStreaming = saved.flashStreaming
                systemPromptText = saved.systemPrompt
            } else {
                // Reset to defaults for new model
                val effCap = if (visionInput) minOf(newBaseCap, 8192) else newBaseCap
                val defaultCtx = minOf(4096, effCap)
                contextWindowValue = defaultCtx
                contextWindowText = defaultCtx.toString()
                val defaultMax = minOf(4096, defaultCtx)
                maxTokensValue = defaultMax
                maxTokensText = defaultMax.toString()
                topK = 64
                topP = 0.95f
                temperature = 1.0f
                useGpu = if (newIsGemma4_12B) true else newDefaultUseGpu
                useNpu = false
                disableVision = newIsGemma3n || newIsGemma4Small || newIsGemma4_12B || !visionInput
                disableAudio = newIsGemma3n || newIsGemma4Small || newIsGemma4_12B
                enableThinking = true
                agentToolsEnabled = !(newIsGemma4Small || newIsGemma4_12B)
                mtpEnabled = com.llmhub.llmhub.data.ModelData.defaultMtpEnabled(model)
                systemPromptText = ""
                gpuLayers = gpuLayerLimit
            }
        } catch (e: Exception) {
            // Reset to defaults on error
            val effCap = if (visionInput) minOf(newBaseCap, 8192) else newBaseCap
            val defaultCtx = minOf(4096, effCap)
            contextWindowValue = defaultCtx
            contextWindowText = defaultCtx.toString()
            val defaultMax = minOf(4096, defaultCtx)
            maxTokensValue = defaultMax
            maxTokensText = defaultMax.toString()
            topK = 64
            topP = 0.95f
            temperature = 1.0f
            useGpu = if (newIsGemma4_12B) true else newDefaultUseGpu
            useNpu = false
            disableVision = newIsGemma3n || newIsGemma4Small || newIsGemma4_12B || !visionInput
            disableAudio = newIsGemma3n || newIsGemma4Small || newIsGemma4_12B
            enableThinking = true
            agentToolsEnabled = !(newIsGemma4Small || newIsGemma4_12B)
            mtpEnabled = com.llmhub.llmhub.data.ModelData.defaultMtpEnabled(model)
            systemPromptText = ""
            gpuLayers = gpuLayerLimit
        }
        // After the saved flash streaming choice is restored, so the NPU check never acts on the default.
        expertsNotOnNpu = experts
        appliedModelName = model.name
    }

    fun applyCachedModelValues(model: LLMModel): Boolean {
        val saved = modelPrefs.peekModelConfig(model.name) ?: return false
        val facts = GgufLayerLimits.cachedFacts(context, model) ?: return false
        val mtp = com.llmhub.llmhub.inference.LiteRtLmInferenceService.cachedMtpSwitch(context, model) ?: return false
        applyModelValues(model, saved, facts.layers, facts.context, facts.moe, mtp, facts.npuCannotStreamExperts)
        return true
    }

    // Load saved config when model changes
    LaunchedEffect(selectedModel?.name) {
        selectedModel?.let { model ->
            if (appliedModelName == model.name) return@let
            val layers = withContext(Dispatchers.IO) { GgufLayerLimits.forModel(context, model) }
            val fileContext = withContext(Dispatchers.IO) { GgufLayerLimits.contextForModel(context, model) }
            val moe = withContext(Dispatchers.IO) { GgufLayerLimits.isMoe(context, model) }
            val mtp = withContext(Dispatchers.IO) {
                com.llmhub.llmhub.inference.LiteRtLmInferenceService.supportsMtpSwitch(context, model)
            }
            val experts = withContext(Dispatchers.IO) { GgufLayerLimits.npuCannotStreamExperts(context, model) }
            val savedConfig = withContext(Dispatchers.IO) { runCatching { modelPrefs.getModelConfig(model.name) } }
            applyModelValues(model, savedConfig, layers, fileContext, moe, mtp, experts)
        }
    }

    LaunchedEffect(selectedModel?.name, canSelectAccelerator, canUseNpuForSelectedModel) {
        val isGemma4_12B = selectedModel?.modelFormat == "litertlm" &&
            (selectedModel?.name?.contains("Gemma-4 12B", ignoreCase = true) == true ||
                selectedModel?.name?.contains("Gemma 4 12B", ignoreCase = true) == true)
        if (isGemma4_12B) {
            useGpu = true
            useNpu = false
            return@LaunchedEffect
        }
        if (!canSelectAccelerator) {
            useGpu = false
            useNpu = false
            return@LaunchedEffect
        }
        if (!canUseNpuForSelectedModel && useNpu) {
            useNpu = false
        }
    }

    // The NPU is left out of the list for these experts with flash streaming on; a saved NPU choice moves to the CPU,
    // which is where the engine streams them anyway.
    LaunchedEffect(isMoeModel, flashStreaming, expertsNotOnNpu, useNpu) {
        if (isMoeModel && flashStreaming && expertsNotOnNpu && useNpu) {
            useGpu = false
            useNpu = false
            onBackendSelected(LlmBackend.CPU, null)
        }
    }

    LaunchedEffect(selectedModelSupportsVisionInput) {
        if (!selectedModelSupportsVisionInput) {
            disableVision = true
        }
    }
    
    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp)
                .padding(bottom = 32.dp)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // Title
            Text(
                text = stringResource(R.string.feature_settings_title),
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold
            )
            
            // Model Selector Card
            Card(
                shape = RoundedCornerShape(24.dp),
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.surfaceVariant
                ),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    // Select Model Title
                    Text(
                        text = stringResource(R.string.select_model_title),
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.primary
                    )
                    
                    if (availableModels.isEmpty()) {
                        // No models available
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                Icons.Default.Warning,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.error
                            )
                            Column {
                                Text(
                                    text = stringResource(R.string.no_models_available),
                                    style = MaterialTheme.typography.bodyMedium,
                                    fontWeight = FontWeight.Medium
                                )
                                Text(
                                    text = stringResource(R.string.download_models_first),
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    } else {
                        // Model Dropdown
                        ExposedDropdownMenuBox(
                            expanded = showModelMenu,
                            onExpandedChange = { showModelMenu = !showModelMenu }
                        ) {
                            OutlinedTextField(
                                value = selectedModel?.name ?: stringResource(R.string.select_model),
                                onValueChange = {},
                                readOnly = true,
                                label = { Text(stringResource(R.string.select_model)) },
                                trailingIcon = { 
                                    ExposedDropdownMenuDefaults.TrailingIcon(expanded = showModelMenu) 
                                },
                                leadingIcon = {
                                    Icon(Icons.Default.Memory, contentDescription = null)
                                },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .menuAnchor(),
                                colors = ExposedDropdownMenuDefaults.outlinedTextFieldColors(),
                                shape = RoundedCornerShape(16.dp)
                            )
                            ExposedDropdownMenu(
                                expanded = showModelMenu,
                                onDismissRequest = { showModelMenu = false }
                            ) {
                                availableModels.forEach { model ->
                                    DropdownMenuItem(
                                        text = { 
                                            Column {
                                                Row(
                                                    verticalAlignment = Alignment.CenterVertically
                                                ) {
                                                    Text(
                                                        text = model.name,
                                                        style = MaterialTheme.typography.bodyMedium,
                                                        fontWeight = FontWeight.Medium,
                                                        modifier = Modifier.weight(1f)
                                                    )
                                                    // Vision badge
                                                    if (model.supportsVision) {
                                                        Spacer(modifier = Modifier.width(4.dp))
                                                        Icon(
                                                            Icons.Default.RemoveRedEye,
                                                            contentDescription = null,
                                                            modifier = Modifier.size(14.dp),
                                                            tint = MaterialTheme.colorScheme.tertiary
                                                        )
                                                    }
                                                    // Audio badge
                                                    if (model.supportsAudio) {
                                                        Spacer(modifier = Modifier.width(4.dp))
                                                        Icon(
                                                            Icons.Default.Mic,
                                                            contentDescription = null,
                                                            modifier = Modifier.size(14.dp),
                                                            tint = MaterialTheme.colorScheme.secondary
                                                        )
                                                    }
                                                }
                                                // Context window info
                                                if (model.contextWindowSize > 0) {
                                                    Text(
                                                        text = stringResource(
                                                            R.string.context_multimodal_format,
                                                            model.contextWindowSize / 1024,
                                                            when {
                                                                model.supportsVision && model.supportsAudio -> stringResource(R.string.vision_audio_text)
                                                                model.supportsVision -> stringResource(R.string.multimodal)
                                                                model.supportsAudio -> stringResource(R.string.audio_text)
                                                                else -> stringResource(R.string.text_only)
                                                            }
                                                        ),
                                                        style = MaterialTheme.typography.bodySmall,
                                                        color = MaterialTheme.colorScheme.onSurfaceVariant
                                                    )
                                                }
                                            }
                                        },
                                        onClick = {
                                            applyCachedModelValues(model)
                                            selectedModel = model
                                            onModelSelected(model)
                                            showModelMenu = false
                                        },
                                        leadingIcon = {
                                            if (selectedModel?.name == model.name) {
                                                Icon(
                                                    Icons.Default.CheckCircle,
                                                    contentDescription = null,
                                                    tint = MaterialTheme.colorScheme.primary
                                                )
                                            }
                                        },
                                        trailingIcon = {
                                            if (currentlyLoadedModel?.name == model.name) {
                                                Icon(
                                                    Icons.Default.Check,
                                                    contentDescription = stringResource(R.string.currently_loaded),
                                                    tint = MaterialTheme.colorScheme.primary,
                                                    modifier = Modifier.size(18.dp)
                                                )
                                            }
                                        }
                                    )
                                }
                            }
                        }
                        
                        // Backend Selection
                        if (showBackendSelection) {
                            ExposedDropdownMenuBox(
                                expanded = showBackendMenu,
                                onExpandedChange = { showBackendMenu = !showBackendMenu }
                            ) {
                                OutlinedTextField(
                                    value = when {
                                        useNpu -> stringResource(R.string.backend_npu)
                                        useGpu -> stringResource(R.string.backend_gpu)
                                        else -> stringResource(R.string.backend_cpu)
                                    },
                                    onValueChange = {},
                                    readOnly = true,
                                    label = { Text(stringResource(R.string.select_backend)) },
                                    supportingText = if (useNpu && selectedModel?.modelFormat == "gguf") {
                                        { Text(stringResource(R.string.npu_large_model_hint)) }
                                    } else null,
                                    trailingIcon = { 
                                        ExposedDropdownMenuDefaults.TrailingIcon(expanded = showBackendMenu) 
                                    },
                                    leadingIcon = {
                                        Icon(
                                            when {
                                                useNpu -> Icons.Default.Bolt
                                                useGpu -> Icons.Default.Speed
                                                else -> Icons.Default.Computer
                                            },
                                            contentDescription = null
                                        )
                                    },
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .menuAnchor(),
                                    colors = ExposedDropdownMenuDefaults.outlinedTextFieldColors(),
                                    shape = RoundedCornerShape(16.dp)
                                )
                                ExposedDropdownMenu(
                                    expanded = showBackendMenu,
                                    onDismissRequest = { showBackendMenu = false }
                                ) {
                                    DropdownMenuItem(
                                        text = { Text(stringResource(R.string.backend_cpu)) },
                                        onClick = {
                                            useGpu = false
                                            useNpu = false
                                            onBackendSelected(LlmBackend.CPU, null)
                                            showBackendMenu = false
                                        },
                                        leadingIcon = { Icon(Icons.Default.Computer, contentDescription = null) },
                                        trailingIcon = {
                                            if (!useGpu && !useNpu) {
                                                Icon(Icons.Default.CheckCircle, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                                            }
                                        }
                                    )

                                    // GPU option (clears any NPU device)
                                    DropdownMenuItem(
                                        text = { Text(stringResource(R.string.backend_gpu)) },
                                        onClick = {
                                            useGpu = true
                                            useNpu = false
                                            onBackendSelected(LlmBackend.GPU, null)
                                            showBackendMenu = false
                                        },
                                        leadingIcon = { Icon(Icons.Default.Speed, contentDescription = null) },
                                        trailingIcon = {
                                            if (useGpu && !useNpu) {
                                                Icon(Icons.Default.CheckCircle, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                                            }
                                        }
                                    )

                                    // NPU option for GGUF on Qualcomm Hexagon
                                    // Flash streaming reads the prompt on the NPU only when it can multiply by every expert type.
                                    val showNpuOption = canUseNpuForSelectedModel && !(isMoeModel && flashStreaming && expertsNotOnNpu)
                                    if (showNpuOption) {
                                        DropdownMenuItem(
                                            text = { NpuOptionText(showLargeModelHint = selectedModel?.modelFormat == "gguf") },
                                            onClick = {
                                                useGpu = true
                                                useNpu = true
                                                onBackendSelected(LlmBackend.GPU, "dev0")
                                                showBackendMenu = false
                                            },
                                            leadingIcon = { Icon(Icons.Default.Bolt, contentDescription = null) },
                                            trailingIcon = {
                                                if (useGpu && useNpu) {
                                                    Icon(Icons.Default.CheckCircle, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                                                }
                                            }
                                        )
                                    }
                                }
                            }
                        }
                        
                        // Load/Unload button
                        if (currentlyLoadedModel?.name == selectedModel?.name) {
                            // Unload button
                            OutlinedButton(
                                onClick = onUnloadModel,
                                modifier = Modifier.fillMaxWidth(),
                                shape = RoundedCornerShape(16.dp),
                                enabled = !isLoadingModel
                            ) {
                                Icon(Icons.Default.PowerOff, contentDescription = null)
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(stringResource(R.string.unload_model))
                            }
                        } else {
                            // Load button
                            Button(
                                onClick = {
                                    selectedModel?.let { model ->
                                        // Max tokens slider is gone — use context window as the generation cap
                                        val finalMax = contextWindowValue.coerceIn(1, baseMaxTokensCap)
                                        val finalCtxWindow = contextWindowValue.coerceIn(1, baseMaxTokensCap)
                                        // Models without a backend choice (NPU-only chat models, Mistral 5 Nano on the CPU) still
                                        // pass one, so the sheet's vision/audio settings load as saved and the first message
                                        // doesn't reload.
                                        val backend = if (canSelectAccelerator) {
                                            if (useGpu) LlmBackend.GPU else LlmBackend.CPU
                                        } else if (com.llmhub.llmhub.data.ModelData.isLiteRtLmNpuChatModel(model) || model.isMistral5Nano()) {
                                            LlmBackend.CPU
                                        } else null
                                        val deviceId = if (useNpu) "dev0" else null
                                        
                                        // Save config, then load: the load reads the saved config, so it must be what this screen
                                        // shows. The save finishes even though the sheet closes (it used to be cancelled with the
                                        // sheet, and a GPU choice loaded on the saved CPU setting).
                                        scope.launch {
                                            withContext(Dispatchers.IO + kotlinx.coroutines.NonCancellable) {
                                            try {
                                                val cfg = ModelConfig(
                                                    maxTokens = finalMax,
                                                    topK = topK,
                                                    topP = topP,
                                                    temperature = if (isGeminiNano) temperature.coerceIn(0f, 1f) else temperature,
                                                    backend = backend?.name,
                                                    deviceId = deviceId,
                                                    disableVision = disableVision,
                                                    disableAudio = disableAudio,
                                                    nGpuLayers = gpuLayers,
                                                    enableThinking = enableThinking,
                                                    agentToolsEnabled = agentToolsEnabled,
                                                    mtpEnabled = mtpEnabled,
                                                    flashStreaming = flashStreaming,
                                                    thinkingEffort = thinkingEffort,
                                                    systemPrompt = systemPromptText.trim(),
                                                    contextWindow = finalCtxWindow
                                                )
                                                modelPrefs.setModelConfig(model.name, cfg)
                                            } catch (_: Exception) {}
                                            }
                                            onLoadModel(model, finalMax, topK, topP, temperature, backend, deviceId, disableVision, disableAudio, gpuLayers, enableThinking, finalCtxWindow, agentToolsEnabled)
                                        }
                                    }
                                },
                                modifier = Modifier.fillMaxWidth(),
                                shape = RoundedCornerShape(16.dp),
                                enabled = selectedModel != null && !isLoadingModel
                            ) {
                                // Static text, no spinner: animating while a model loads on the GPU can cause an ANR.
                                Text(stringResource(if (isLoadingModel) R.string.model_loading else R.string.load_model))
                            }
                        }
                    }
                }
            }
            
            // Model Configs Section (only show when a model is selected)
            if (selectedModel != null) {
                key(appliedModelName) {
                    Card(
                        shape = RoundedCornerShape(24.dp),
                        colors = CardDefaults.cardColors(
                            containerColor = MaterialTheme.colorScheme.surfaceVariant
                        ),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            // Model Configs Title
                            Text(
                                text = stringResource(R.string.model_configs_title),
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.Bold,
                                color = MaterialTheme.colorScheme.primary
                            )
                        
                            if (!isGeminiNano) {
                            // Context Window
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Text(
                                    text = stringResource(R.string.context_window_size),
                                    style = MaterialTheme.typography.bodyMedium
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(
                                    text = "${baseMaxTokensCap} ${stringResource(R.string.max)}",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Slider(
                                    value = contextWindowValue.toFloat(),
                                    onValueChange = {
                                        val intVal = it.toInt().coerceIn(1, baseMaxTokensCap)
                                        contextWindowValue = intVal
                                        contextWindowText = intVal.toString()
                                        // Keep max tokens <= context window
                                        if (maxTokensValue > intVal) {
                                            maxTokensValue = intVal
                                            maxTokensText = intVal.toString()
                                        }
                                    },
                                    valueRange = 1f..maxOf(1f, baseMaxTokensCap.toFloat()),
                                    modifier = Modifier.weight(1f).height(36.dp),
                                    thumb = {
                                        SliderDefaults.Thumb(
                                            interactionSource = remember { androidx.compose.foundation.interaction.MutableInteractionSource() },
                                            thumbSize = androidx.compose.ui.unit.DpSize(24.dp, 24.dp)
                                        )
                                    }
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                OutlinedTextField(
                                    value = contextWindowText,
                                    onValueChange = { input ->
                                        val numeric = input.filter { it.isDigit() }
                                        val intVal = numeric.toIntOrNull() ?: 0
                                        val clamped = intVal.coerceIn(1, baseMaxTokensCap)
                                        contextWindowText = clamped.toString()
                                        contextWindowValue = clamped
                                        if (maxTokensValue > clamped) {
                                            maxTokensValue = clamped
                                            maxTokensText = clamped.toString()
                                        }
                                    },
                                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                                    singleLine = true,
                                    modifier = Modifier.width(72.dp)
                                )
                            }

                            }

                            // TopK
                            Text(
                                text = stringResource(R.string.top_k),
                                style = MaterialTheme.typography.bodyMedium
                            )
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Slider(
                                    value = topK.toFloat(),
                                    onValueChange = { topK = it.toInt() },
                                    valueRange = 1f..256f,
                                    modifier = Modifier.weight(1f).height(28.dp),
                                    thumb = {
                                        SliderDefaults.Thumb(
                                            interactionSource = remember { androidx.compose.foundation.interaction.MutableInteractionSource() },
                                            thumbSize = androidx.compose.ui.unit.DpSize(24.dp, 24.dp)
                                        )
                                    }
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                OutlinedTextField(
                                    value = topK.toString(),
                                    onValueChange = { v -> topK = v.filter { it.isDigit() }.toIntOrNull() ?: topK },
                                    modifier = Modifier.width(72.dp),
                                    singleLine = true
                                )
                            }
                        
                            if (!isGeminiNano) {
                            // TopP
                            Text(
                                text = stringResource(R.string.top_p),
                                style = MaterialTheme.typography.bodyMedium
                            )
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Slider(
                                    value = topP,
                                    onValueChange = { topP = it },
                                    valueRange = 0.0f..1.0f,
                                    modifier = Modifier.weight(1f).height(28.dp),
                                    thumb = {
                                        SliderDefaults.Thumb(
                                            interactionSource = remember { androidx.compose.foundation.interaction.MutableInteractionSource() },
                                            thumbSize = androidx.compose.ui.unit.DpSize(24.dp, 24.dp)
                                        )
                                    }
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                OutlinedTextField(
                                    value = String.format("%.2f", topP),
                                    onValueChange = { v -> topP = v.toFloatOrNull() ?: topP },
                                    modifier = Modifier.width(72.dp),
                                    singleLine = true
                                )
                            }
                        
                            }

                            // Temperature
                            Text(
                                text = stringResource(R.string.temperature),
                                style = MaterialTheme.typography.bodyMedium
                            )
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Slider(
                                    value = if (isGeminiNano) temperature.coerceIn(0f, 1f) else temperature,
                                    onValueChange = { temperature = it },
                                    valueRange = if (isGeminiNano) 0.0f..1.0f else 0.0f..2.0f,
                                    modifier = Modifier.weight(1f).height(28.dp),
                                    thumb = {
                                        SliderDefaults.Thumb(
                                            interactionSource = remember { androidx.compose.foundation.interaction.MutableInteractionSource() },
                                            thumbSize = androidx.compose.ui.unit.DpSize(24.dp, 24.dp)
                                        )
                                    }
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                OutlinedTextField(
                                    value = String.format("%.2f", if (isGeminiNano) temperature.coerceIn(0f, 1f) else temperature),
                                    onValueChange = { v -> temperature = v.toFloatOrNull()?.let { if (isGeminiNano) it.coerceIn(0f, 1f) else it } ?: temperature },
                                    modifier = Modifier.width(72.dp),
                                    singleLine = true
                                )
                            }
                        
                            // GPU Layers (GGUF + GPU/NPU only)
                            // A flash-streamed MoE model reads the prompt on the GPU/NPU and decodes on the CPU: no layers setting.
                            // Shown once the file's layer count is read, never with the 999 placeholder.
                            if (selectedModel?.modelFormat == "gguf" && (useGpu || useNpu) && !(isMoeModel && flashStreaming) &&
                                gpuLayerLimit != GgufLayerLimits.UNKNOWN) {
                                Text(
                                    text = stringResource(R.string.gpu_layers_label, gpuLayers),
                                    style = MaterialTheme.typography.bodyMedium
                                )
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    modifier = Modifier.fillMaxWidth()
                                ) {
                                    Slider(
                                        value = gpuLayers.toFloat(),
                                        onValueChange = { gpuLayers = it.toInt(); layersBeforeNpuCap = null },
                                        valueRange = 0f..layerMax.toFloat(),
                                        modifier = Modifier.weight(1f).height(28.dp),
                                        thumb = {
                                            SliderDefaults.Thumb(
                                                interactionSource = remember { androidx.compose.foundation.interaction.MutableInteractionSource() },
                                                thumbSize = androidx.compose.ui.unit.DpSize(24.dp, 24.dp)
                                            )
                                        }
                                    )
                                    Spacer(modifier = Modifier.width(8.dp))
                                    OutlinedTextField(
                                        value = gpuLayers.toString(),
                                        onValueChange = { v ->
                                            v.filter { it.isDigit() }.toIntOrNull()?.let {
                                                gpuLayers = it.coerceIn(0, layerMax)
                                                layersBeforeNpuCap = null
                                            }
                                        },
                                        modifier = Modifier.width(72.dp),
                                        singleLine = true
                                    )
                                }
                            }

                            // Modality options (Vision/Audio toggles)
                            if (selectedModelSupportsVisionInput || selectedModelSupportsAudioInput) {
                                Spacer(modifier = Modifier.height(4.dp))
                                Text(
                                    text = stringResource(R.string.modality_options),
                                    style = MaterialTheme.typography.bodyMedium
                                )
                            
                                // A GGUF model's projector holds its vision and audio encoders together and llama.cpp
                                // loads it whole, so one switch turns both on or off.
                                val oneProjectorSwitch = selectedModel?.modelFormat == "gguf" &&
                                    selectedModelSupportsVisionInput && selectedModelSupportsAudioInput
                                if (oneProjectorSwitch) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Text(
                                            text = stringResource(R.string.enable_vision_audio),
                                            style = MaterialTheme.typography.bodyMedium
                                        )
                                        Switch(
                                            checked = !disableVision && !disableAudio,
                                            onCheckedChange = { disableVision = !it; disableAudio = !it }
                                        )
                                    }
                                }

                                // Vision toggle
                                if (selectedModelSupportsVisionInput && !oneProjectorSwitch) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Text(
                                            text = stringResource(R.string.enable_vision),
                                            style = MaterialTheme.typography.bodyMedium
                                        )
                                        Switch(
                                            checked = !disableVision,
                                            onCheckedChange = { disableVision = !it }
                                        )
                                    }
                                }
                            
                                // Audio toggle
                                if (selectedModelSupportsAudioInput && !oneProjectorSwitch) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Text(
                                            text = stringResource(R.string.enable_audio),
                                            style = MaterialTheme.typography.bodyMedium
                                        )
                                        Switch(
                                            checked = !disableAudio,
                                            onCheckedChange = { disableAudio = !it }
                                        )
                                    }
                                }
                            }

                            // Flash streaming (MoE GGUF only), saved at once so the next load reads it
                            if (isMoeModel) {
                                FlashStreamingSwitch(checked = flashStreaming) { enabled ->
                                    flashStreaming = enabled
                                    selectedModel?.let { m ->
                                        scope.launch(Dispatchers.IO) {
                                            try {
                                                val cfg = (modelPrefs.getModelConfig(m.name)
                                                    ?: com.llmhub.llmhub.data.defaultConfigForModel(m)).copy(flashStreaming = enabled)
                                                modelPrefs.setModelConfig(m.name, cfg)
                                            } catch (_: Exception) {}
                                        }
                                    }
                                }
                            }

                            // Thinking toggle (visible for reasoning/thinking models and GPT-OSS Harmony)
                            val thinkingLevels = com.llmhub.llmhub.data.ThinkingLevels.forModel(selectedModel)
                            if (isThinkingOrHarmonyModel && thinkingLevels != null) {
                                // A model with thinking levels (ThinkingLevels), saved at once so the next reply reads it
                                ThinkingLevelRow(thinkingLevels, enableThinking, thinkingEffort) { enabled, effort ->
                                    enableThinking = enabled
                                    thinkingEffort = effort
                                    selectedModel?.let { m ->
                                        scope.launch(Dispatchers.IO) {
                                            try {
                                                val cfg = (modelPrefs.getModelConfig(m.name)
                                                    ?: com.llmhub.llmhub.data.defaultConfigForModel(m)).copy(thinkingEffort = effort)
                                                modelPrefs.setModelConfig(m.name, cfg)
                                            } catch (_: Exception) {}
                                        }
                                    }
                                }
                            } else if (isThinkingOrHarmonyModel) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Text(
                                        text = stringResource(R.string.enable_thinking),
                                        style = MaterialTheme.typography.bodyMedium
                                    )
                                    Switch(
                                        checked = enableThinking,
                                        onCheckedChange = {
                                            enableThinking = it
                                            // Gemma-4 12B's tool chats fail in LiteRT-LM without thinking, so tools go off with it.
                                            if (!it && isGemma4_12B) agentToolsEnabled = false
                                        }
                                    )
                                }
                            }

                            // Agent tools toggle (Gemma-4 with LiteRT-LM only)
                            if (isGemma4Model) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Text(
                                        text = stringResource(R.string.agent_tools_label),
                                        style = MaterialTheme.typography.bodyMedium
                                    )
                                    Switch(
                                        checked = agentToolsEnabled,
                                        onCheckedChange = {
                                            agentToolsEnabled = it
                                            // Gemma-4 12B's tool chats fail in LiteRT-LM without thinking, so tools turn it on.
                                            if (it && isGemma4_12B) enableThinking = true
                                        }
                                    )
                                }
                                Text(
                                    text = stringResource(R.string.agent_tools_description),
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }

                            // MTP toggle (LiteRT-LM models whose file has an MTP drafter)
                            if (mtpAvailable) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Text(
                                        text = stringResource(R.string.mtp_label),
                                        style = MaterialTheme.typography.bodyMedium
                                    )
                                    Switch(
                                        checked = mtpEnabled,
                                        onCheckedChange = { mtpEnabled = it }
                                    )
                                }
                                Text(
                                    text = stringResource(R.string.mtp_description),
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }

                            // Per-model system prompt
                            Text(
                                text = stringResource(R.string.model_system_prompt_label),
                                style = MaterialTheme.typography.bodyMedium
                            )
                            OutlinedTextField(
                                value = systemPromptText,
                                onValueChange = { systemPromptText = it },
                                modifier = Modifier.fillMaxWidth(),
                                placeholder = {
                                    Text(stringResource(R.string.model_system_prompt_hint))
                                },
                                minLines = 2,
                                maxLines = 6
                            )

                            // Performance tip
                            Text(
                                text = stringResource(R.string.gemma3n_performance_tip),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.primary
                            )
                        
                            // Reset to Defaults button
                            TextButton(
                                onClick = {
                                    selectedModel?.let { model ->
                                        // Remove saved config
                                        scope.launch(Dispatchers.IO) {
                                            try {
                                                modelPrefs.removeModelConfig(model.name)
                                            } catch (_: Exception) {}
                                        }
                                    
                                        // Reset to defaults
                                        val newMaxTokensCap = baseMaxTokensCap
                                        val newIsGemma3n = model.name.contains("Gemma-3n", ignoreCase = true)
                                        val newIsPhi4Mini = model.name.contains("Phi-4 Mini", ignoreCase = true)
                                        val newDefaultUseGpu = if (newIsPhi4Mini) false else model.defaultLlmBackend() == LlmBackend.GPU
                                        val defaultCtx = minOf(4096, newMaxTokensCap)
                                        val defaultMax = minOf(4096, defaultCtx)
                                    
                                        contextWindowValue = defaultCtx
                                        contextWindowText = defaultCtx.toString()
                                        maxTokensValue = defaultMax
                                        maxTokensText = defaultMax.toString()
                                        topK = 64
                                        topP = 0.95f
                                        temperature = 1.0f
                                        useGpu = newDefaultUseGpu
                                        useNpu = false
                                        disableVision = newIsGemma3n || isGemma4Model || !selectedModelSupportsVisionInput
                                        disableAudio = newIsGemma3n || isGemma4Model
                                        enableThinking = true
                                        agentToolsEnabled = !isGemma4Model
                                        mtpEnabled = com.llmhub.llmhub.data.ModelData.defaultMtpEnabled(selectedModel)
                                        systemPromptText = ""
                                    }
                                },
                                modifier = Modifier.align(Alignment.End)
                            ) {
                                Text(stringResource(R.string.reset_to_defaults))
                            }
                        }
                    }
                }
            }
        }
    }
}
