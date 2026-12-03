package com.llmhub.llmhub.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Bolt
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Computer
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.PowerOff
import androidx.compose.material.icons.filled.RemoveRedEye
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.dp
import androidx.compose.foundation.interaction.MutableInteractionSource
import com.llmhub.llmhub.inference.LlmBackend
import com.llmhub.llmhub.data.defaultLlmBackend
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.GgufLayerLimits
import com.llmhub.llmhub.data.isGemma4GgufThinking
import com.llmhub.llmhub.data.isLfm3
import com.llmhub.llmhub.data.isInkling2
import com.llmhub.llmhub.data.ModelConfig
import com.llmhub.llmhub.data.ModelPreferences
import com.llmhub.llmhub.data.hasDownloadedVisionProjector
import com.llmhub.llmhub.data.requiresExternalVisionProjector
import androidx.compose.runtime.rememberCoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun FeatureModelSettingsSheet(
    availableModels: List<LLMModel>,
    initialSelectedModel: LLMModel?,
    initialSelectedBackend: LlmBackend?,
    initialSelectedNpuDeviceId: String?,
    initialMaxTokens: Int,
    currentlyLoadedModel: LLMModel?,
    isLoadingModel: Boolean,
    onModelSelected: (LLMModel) -> Unit,
    onBackendSelected: (LlmBackend, String?) -> Unit,
    onMaxTokensChanged: (Int) -> Unit,
    onLoadModel: (model: LLMModel, maxTokens: Int, backend: LlmBackend?, deviceId: String?, nGpuLayers: Int, enableThinking: Boolean) -> Unit,
    onUnloadModel: () -> Unit,
    onDismiss: () -> Unit,
    /** This feature's own saved thinking choice for an LFM3 model (off until the user turns it on). */
    lfm3Thinking: (LLMModel) -> Boolean = { false },
    /** This feature's own settings store (a [com.llmhub.llmhub.data.ConfigScope] value): nothing is shared with AI Chat. */
    configScope: String,
    /** This feature's saved context window for a model, shown when the sheet switches to that model. */
    maxTokensForModel: (LLMModel) -> Int,
    extraModelConfigsContent: (@Composable ColumnScope.() -> Unit)? = null
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val modelPrefs = ModelPreferences(context, configScope)

    var showModelMenu by remember { mutableStateOf(false) }
    var showBackendMenu by remember { mutableStateOf(false) }
    var selectedModel by remember { mutableStateOf(initialSelectedModel ?: currentlyLoadedModel ?: availableModels.firstOrNull()) }

    var ggufContextLimit by remember(selectedModel?.name) { mutableStateOf<Int?>(null) }
    var ggufContextChecked by remember(selectedModel?.name) { mutableStateOf(false) }
    val baseMaxTokensCap = ggufContextLimit
        ?: selectedModel?.let { it.contextWindowSize }
        ?: 4096
    val isLiteRtLm = remember(selectedModel) { selectedModel?.modelFormat == "litertlm" }
    val isPhi4Mini = remember(selectedModel) {
        selectedModel?.name?.contains("Phi-4 Mini", ignoreCase = true) == true
    }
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
                DeviceInfo.isLlamaCppHexagonSupported()
        }
    }

    var maxTokensValue by remember { mutableStateOf(minOf(initialMaxTokens.coerceAtLeast(1), baseMaxTokensCap.coerceAtLeast(1))) }
    var maxTokensText by remember { mutableStateOf(maxTokensValue.toString()) }
    var useGpu by remember {
        mutableStateOf(
            when (initialSelectedBackend) {
                LlmBackend.GPU -> true
                LlmBackend.CPU -> false
                else -> defaultUseGpu
            }
        )
    }
    var useNpu by remember(initialSelectedBackend, initialSelectedNpuDeviceId, selectedModel) {
        mutableStateOf(
            initialSelectedNpuDeviceId != null
        )
    }
    var gpuLayers by remember { mutableStateOf(999) }
    var gpuLayerLimit by remember { mutableIntStateOf(GgufLayerLimits.UNKNOWN) }
    var enableThinking by remember { mutableStateOf(true) }
    // MTP (LiteRT-LM speculative decoding): shown only when the model's file has an MTP drafter; shared with AI Chat.
    var mtpEnabled by remember { mutableStateOf(false) }
    // Keyed on the model: a previous model's MTP drafter must not show the switch for a GGUF or other model.
    var mtpAvailable by remember(selectedModel?.name) { mutableStateOf(false) }
    var thinkingEffort by remember(selectedModel?.name) { mutableFloatStateOf(com.llmhub.llmhub.data.INKLING_DEFAULT_EFFORT) }
    var isMoeModel by remember(selectedModel?.name) { mutableStateOf(false) }
    var flashStreaming by remember(selectedModel?.name) { mutableStateOf(true) }
    var expertsNotOnNpu by remember(selectedModel?.name) { mutableStateOf(false) }

    LaunchedEffect(selectedModel?.name) {
        selectedModel?.let { model ->
            gpuLayerLimit = GgufLayerLimits.UNKNOWN
            // The new model's saved settings (or defaults) and its MTP switch come first: reading a large GGUF file's
            // layers, context and experts below can take ~10 s, and the previous model's settings stayed on screen
            // until it finished.
            val saved = modelPrefs.getModelConfig(model.name)
            mtpEnabled = saved?.mtpEnabled ?: com.llmhub.llmhub.data.ModelData.defaultMtpEnabled(model)
            if (saved != null) {
                gpuLayers = saved.nGpuLayers
                enableThinking = saved.enableThinking
                thinkingEffort = saved.thinkingEffort
                flashStreaming = saved.flashStreaming
                if (currentlyLoadedModel?.name != model.name) {
                    useGpu = saved.backend == "GPU"
                    useNpu = saved.backend == "GPU" && saved.deviceId == "dev0"
                }
            } else {
                gpuLayers = GgufLayerLimits.UNKNOWN
                if (currentlyLoadedModel?.name != model.name) {
                    useGpu = defaultUseGpu
                    useNpu = false
                }
            }
            // The saved per-model config belongs to AI Chat, where LFM3 thinks by default.
            if (model.isLfm3()) enableThinking = lfm3Thinking(model)
            mtpAvailable = withContext(Dispatchers.IO) {
                com.llmhub.llmhub.inference.LiteRtLmInferenceService.supportsMtpSwitch(context, model)
            }

            val (layers, fileContext) = withContext(Dispatchers.IO) {
                GgufLayerLimits.forModel(context, model) to GgufLayerLimits.contextForModel(context, model)
            }
            isMoeModel = withContext(Dispatchers.IO) { GgufLayerLimits.isMoe(context, model) }
            gpuLayerLimit = layers ?: GgufLayerLimits.UNKNOWN
            ggufContextLimit = fileContext
            if (fileContext != null) {
                maxTokensValue = maxTokensForModel(model).coerceIn(1, fileContext)
            }
            ggufContextChecked = true
            gpuLayers = (saved?.nGpuLayers ?: gpuLayerLimit).coerceIn(0, gpuLayerLimit)
            expertsNotOnNpu = withContext(Dispatchers.IO) { GgufLayerLimits.npuCannotStreamExperts(context, model) }
        }
    }

    val isThinkingOrHarmonyModel by remember(selectedModel) {
        derivedStateOf {
            val model = selectedModel ?: return@derivedStateOf false
            val name = model.name.lowercase()
            if (model.isLfm3()) {
                return@derivedStateOf true
            }
            if (name.contains("lfm2.5-8b-a1b") || name.contains("lfm-2.5 2.6b") || name.contains("lfm")) {
                return@derivedStateOf false
            }
            if (name.contains("gemma-4") || name.contains("gemma 4") || name.contains("gemma_4")) {
                return@derivedStateOf model.modelFormat == "litertlm" || model.isGemma4GgufThinking()
            }
            if (name.contains("muse glimmer") || name.contains("muse-glimmer")) {
                return@derivedStateOf false
            }
            if (name.contains("granite-4.2") || name.contains("granite 4.2")) {
                return@derivedStateOf false
            }
            name.contains("thinking") || name.contains("reasoning") ||
                name.contains("gpt-oss") || name.contains("gpt_oss") ||
                model.supportsThinking
        }
    }

    val selectedModelSupportsVisionInput by remember(selectedModel, context) {
        derivedStateOf {
            selectedModel?.let { model ->
                model.supportsVision &&
                    (!model.requiresExternalVisionProjector() || model.hasDownloadedVisionProjector(context))
            } == true
        }
    }

    // The model whose context the slider holds: switching models shows the new model's own saved context, never the
    // previous model's value.
    var contextModelName by remember { mutableStateOf(selectedModel?.name) }
    LaunchedEffect(selectedModel?.name, baseMaxTokensCap, isGemma4_12B, ggufContextChecked) {
        if (selectedModel?.modelFormat == "gguf" && !ggufContextChecked) return@LaunchedEffect
        var switchedModel = false
        selectedModel?.let { model ->
            if (model.name != contextModelName) {
                contextModelName = model.name
                maxTokensValue = maxTokensForModel(model).coerceAtLeast(1)
                switchedModel = true
            }
        }
        // Cap the model's saved value to its context window
        val capped = minOf(maxTokensValue.coerceAtLeast(1), baseMaxTokensCap.coerceAtLeast(1))
        maxTokensValue = capped
        maxTokensText = capped.toString()
        // A model switch only shows the new model's saved value; saving it back here could reach the screen's
        // callback for the previous model (the sheet is a separate window) and overwrite that model's context.
        if (!switchedModel) onMaxTokensChanged(capped)
        if (selectedModel != null) {
            useGpu = if (isGemma4_12B) true else if (isPhi4Mini) false else useGpu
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
            Text(
                text = stringResource(R.string.feature_settings_title),
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold
            )

            Card(
                shape = RoundedCornerShape(24.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Text(
                        text = stringResource(R.string.select_model_title),
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.primary
                    )

                    if (availableModels.isEmpty()) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(Icons.Default.Warning, contentDescription = null, tint = MaterialTheme.colorScheme.error)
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
                        ExposedDropdownMenuBox(
                            expanded = showModelMenu,
                            onExpandedChange = { showModelMenu = !showModelMenu }
                        ) {
                            OutlinedTextField(
                                value = selectedModel?.name ?: stringResource(R.string.select_model),
                                onValueChange = {},
                                readOnly = true,
                                label = { Text(stringResource(R.string.select_model)) },
                                trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = showModelMenu) },
                                leadingIcon = { Icon(Icons.Default.Memory, contentDescription = null) },
                                modifier = Modifier.fillMaxWidth().menuAnchor(),
                                colors = ExposedDropdownMenuDefaults.outlinedTextFieldColors(),
                                shape = RoundedCornerShape(16.dp)
                            )
                            ExposedDropdownMenu(expanded = showModelMenu, onDismissRequest = { showModelMenu = false }) {
                                availableModels.forEach { model ->
                                    DropdownMenuItem(
                                        text = {
                                            Column {
                                                Row(verticalAlignment = Alignment.CenterVertically) {
                                                    Text(
                                                        text = model.name,
                                                        style = MaterialTheme.typography.bodyMedium,
                                                        fontWeight = FontWeight.Medium,
                                                        modifier = Modifier.weight(1f)
                                                    )
                                                    if (model.supportsVision) {
                                                        Spacer(modifier = Modifier.width(4.dp))
                                                        Icon(Icons.Default.RemoveRedEye, contentDescription = null, modifier = Modifier.size(14.dp), tint = MaterialTheme.colorScheme.tertiary)
                                                    }
                                                    if (model.supportsAudio) {
                                                        Spacer(modifier = Modifier.width(4.dp))
                                                        Icon(Icons.Default.Mic, contentDescription = null, modifier = Modifier.size(14.dp), tint = MaterialTheme.colorScheme.secondary)
                                                    }
                                                }
                                            }
                                        },
                                        onClick = {
                                            selectedModel = model
                                            onModelSelected(model)
                                            showModelMenu = false
                                        },
                                        leadingIcon = {
                                            if (selectedModel?.name == model.name) {
                                                Icon(Icons.Default.CheckCircle, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                                            }
                                        },
                                        trailingIcon = {
                                            if (currentlyLoadedModel?.name == model.name) {
                                                Icon(Icons.Default.Check, contentDescription = stringResource(R.string.currently_loaded), tint = MaterialTheme.colorScheme.primary, modifier = Modifier.size(18.dp))
                                            }
                                        }
                                    )
                                }
                            }
                        }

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
                                    trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = showBackendMenu) },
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
                                    modifier = Modifier.fillMaxWidth().menuAnchor(),
                                    colors = ExposedDropdownMenuDefaults.outlinedTextFieldColors(),
                                    shape = RoundedCornerShape(16.dp)
                                )
                                ExposedDropdownMenu(expanded = showBackendMenu, onDismissRequest = { showBackendMenu = false }) {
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
                                            if (!useGpu) {
                                                Icon(Icons.Default.CheckCircle, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                                            }
                                        }
                                    )

                                    val gpuSupported = com.llmhub.llmhub.data.DeviceInfo.offersGpu(selectedModel)
                                    DropdownMenuItem(
                                        text = {
                                            Column {
                                                Text(stringResource(R.string.backend_gpu))
                                                // Only when the model has no GPU support; GGUF on an older Snapdragon is just greyed out.
                                                if (selectedModel?.supportsGpu != true) {
                                                    Text(
                                                        text = stringResource(R.string.gpu_not_supported),
                                                        style = MaterialTheme.typography.bodySmall,
                                                        color = MaterialTheme.colorScheme.error
                                                    )
                                                }
                                            }
                                        },
                                        onClick = {
                                            if (gpuSupported) {
                                                useGpu = true
                                                useNpu = false
                                                onBackendSelected(LlmBackend.GPU, null)
                                                showBackendMenu = false
                                            }
                                        },
                                        enabled = gpuSupported,
                                        leadingIcon = { Icon(Icons.Default.Speed, contentDescription = null) },
                                        trailingIcon = {
                                            if (useGpu && !useNpu && gpuSupported) {
                                                Icon(Icons.Default.CheckCircle, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                                            }
                                        }
                                    )

                                    // Flash streaming reads the prompt on the NPU only when it can multiply by every expert type.
                                    val showNpuOption = canUseNpuForSelectedModel && !(isMoeModel && flashStreaming && expertsNotOnNpu)
                                    if (showNpuOption) {
                                        DropdownMenuItem(
                                            text = { Text(stringResource(R.string.backend_npu)) },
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

                        if (currentlyLoadedModel?.name == selectedModel?.name) {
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
                            Button(
                                onClick = {
                                    selectedModel?.let { model ->
                                        val finalMax = maxTokensValue.coerceIn(1, baseMaxTokensCap.coerceAtLeast(1))
                                        val backend = if (canSelectAccelerator) {
                                            if (useGpu) LlmBackend.GPU else LlmBackend.CPU
                                        } else null
                                        val deviceId = if (useNpu) "dev0" else null
                                        scope.launch(Dispatchers.IO) {
                                            try {
                                                val base = modelPrefs.getModelConfig(model.name)
                                                    ?: com.llmhub.llmhub.data.defaultConfigForModel(model)
                                                val cfg = base.copy(
                                                    maxTokens = finalMax,
                                                    contextWindow = finalMax,
                                                    backend = backend?.name,
                                                    deviceId = deviceId,
                                                    nGpuLayers = gpuLayers,
                                                    flashStreaming = flashStreaming,
                                                    mtpEnabled = mtpEnabled,
                                                    // LFM3's feature choice is kept by the feature, not in AI Chat's config
                                                    enableThinking = if (model.isLfm3()) base.enableThinking else enableThinking
                                                )
                                                modelPrefs.setModelConfig(model.name, cfg)
                                            } catch (_: Exception) {}
                                        }
                                        onLoadModel(model, finalMax, backend, deviceId, gpuLayers, enableThinking)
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

            if (selectedModel != null) {
                Card(
                    shape = RoundedCornerShape(24.dp),
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier.padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Text(
                            text = stringResource(R.string.model_configs_title),
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.primary
                        )

                        // Context Window
                        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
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
                        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                            Slider(
                                value = maxTokensValue.toFloat(),
                                onValueChange = {
                                    val intVal = it.toInt().coerceIn(1, baseMaxTokensCap.coerceAtLeast(1))
                                    maxTokensValue = intVal
                                    maxTokensText = intVal.toString()
                                    onMaxTokensChanged(intVal)
                                    selectedModel?.let { m ->
                                        scope.launch(Dispatchers.IO) {
                                            try {
                                                val cfg = (modelPrefs.getModelConfig(m.name)
                                                    ?: com.llmhub.llmhub.data.defaultConfigForModel(m)).copy(
                                                    maxTokens = intVal,
                                                    contextWindow = intVal
                                                )
                                                modelPrefs.setModelConfig(m.name, cfg)
                                            } catch (_: Exception) {}
                                        }
                                    }
                                },
                                valueRange = 1f..baseMaxTokensCap.toFloat(),
                                modifier = Modifier.weight(1f).height(36.dp),
                                thumb = {
                                    SliderDefaults.Thumb(
                                        interactionSource = remember { MutableInteractionSource() },
                                        thumbSize = DpSize(24.dp, 24.dp)
                                    )
                                }
                            )
                            Spacer(modifier = Modifier.width(8.dp))
                            OutlinedTextField(
                                value = maxTokensText,
                                onValueChange = { input ->
                                    val numeric = input.filter { it.isDigit() }
                                    val intVal = (numeric.toIntOrNull() ?: 1).coerceIn(1, baseMaxTokensCap.coerceAtLeast(1))
                                    maxTokensText = intVal.toString()
                                    maxTokensValue = intVal
                                    onMaxTokensChanged(intVal)
                                    selectedModel?.let { m ->
                                        scope.launch(Dispatchers.IO) {
                                            try {
                                                val cfg = (modelPrefs.getModelConfig(m.name)
                                                    ?: com.llmhub.llmhub.data.defaultConfigForModel(m)).copy(
                                                    maxTokens = intVal,
                                                    contextWindow = intVal
                                                )
                                                modelPrefs.setModelConfig(m.name, cfg)
                                            } catch (_: Exception) {}
                                        }
                                    }
                                },
                                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                                singleLine = true,
                                modifier = Modifier.width(72.dp)
                            )
                        }

                        // GPU Layers (GGUF + GPU/NPU only)
                        // A flash-streamed MoE model reads the prompt on the GPU/NPU and decodes on the CPU: no layers setting.
                        if (selectedModel?.modelFormat == "gguf" && (useGpu || useNpu) && !(isMoeModel && flashStreaming)) {
                            Text(
                                text = stringResource(R.string.gpu_layers_label, gpuLayers),
                                style = MaterialTheme.typography.bodyMedium
                            )
                            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                                Slider(
                                    value = gpuLayers.toFloat(),
                                    onValueChange = { gpuLayers = it.toInt() },
                                    valueRange = 0f..gpuLayerLimit.toFloat(),
                                    modifier = Modifier.weight(1f).height(28.dp),
                                    thumb = {
                                        SliderDefaults.Thumb(
                                            interactionSource = remember { MutableInteractionSource() },
                                            thumbSize = DpSize(24.dp, 24.dp)
                                        )
                                    }
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                OutlinedTextField(
                                    value = gpuLayers.toString(),
                                    onValueChange = { v -> gpuLayers = v.filter { it.isDigit() }.toIntOrNull()?.coerceIn(0, gpuLayerLimit) ?: gpuLayers },
                                    modifier = Modifier.width(72.dp),
                                    singleLine = true
                                )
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
                            Spacer(modifier = Modifier.height(16.dp))
                        }

                        // Thinking toggle (show only for thinking/reasoning models)
                        val thinkingLevels = com.llmhub.llmhub.data.ThinkingLevels.forModel(selectedModel)
                        if (isThinkingOrHarmonyModel && thinkingLevels != null) {
                            // A model with thinking levels (ThinkingLevels): the level is saved at once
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
                            Spacer(modifier = Modifier.height(16.dp))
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
                                    onCheckedChange = { enableThinking = it }
                                )
                            }
                            Spacer(modifier = Modifier.height(16.dp))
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
                            Spacer(modifier = Modifier.height(16.dp))
                        }

                        extraModelConfigsContent?.invoke(this)
                    }
                }
            }
        }
    }
}

/** The MoE flash streaming switch with its explanation, shared by the model settings sheets. */
@Composable
internal fun FlashStreamingSwitch(checked: Boolean, onCheckedChange: (Boolean) -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 12.dp)) {
            Text(
                text = stringResource(R.string.flash_streaming_title),
                style = MaterialTheme.typography.bodyMedium
            )
            Text(
                text = stringResource(R.string.flash_streaming_hint),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}

/**
 * The flash streaming switch for screens without their own model config state: shown only for a MoE GGUF,
 * reading and saving the model's saved config itself.
 */
@Composable
internal fun FlashStreamingModelSwitch(model: LLMModel?, configScope: String?, state: FlashStreamingState = rememberFlashStreamingState(model, configScope)) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    if (model == null || !state.isMoe) return
    FlashStreamingSwitch(checked = state.enabled) { value ->
        state.enabled = value
        scope.launch(Dispatchers.IO) {
            try {
                val prefs = ModelPreferences(context, configScope)
                val cfg = (prefs.getModelConfig(model.name)
                    ?: com.llmhub.llmhub.data.defaultConfigForModel(model)).copy(flashStreaming = value)
                prefs.setModelConfig(model.name, cfg)
            } catch (_: Exception) {}
        }
    }
}

/** Whether a model is a MoE GGUF and has flash streaming on (its saved config), for screens that show the switch. */
class FlashStreamingState {
    var isMoe by mutableStateOf(false)
    var enabled by mutableStateOf(true)
    /** An expert weight type is one the NPU cannot multiply by (GGUF header). */
    var expertsNotOnNpu by mutableStateOf(false)
    /** Flash streaming will be used: the prompt runs on the GPU/NPU, decode on the CPU, and no layers setting applies. */
    val active: Boolean get() = isMoe && enabled
    /** The NPU option is left out: flash streaming could not read the prompt with these experts on it. */
    val npuHidden: Boolean get() = active && expertsNotOnNpu
}

@Composable
internal fun rememberFlashStreamingState(model: LLMModel?, configScope: String?): FlashStreamingState {
    val context = LocalContext.current
    val state = remember(model?.name) { FlashStreamingState() }
    LaunchedEffect(model?.name) {
        if (model == null) return@LaunchedEffect
        state.isMoe = withContext(Dispatchers.IO) { GgufLayerLimits.isMoe(context, model) }
        state.enabled = ModelPreferences(context, configScope).getModelConfig(model.name)?.flashStreaming ?: true
        state.expertsNotOnNpu = state.isMoe && withContext(Dispatchers.IO) { GgufLayerLimits.npuCannotStreamExperts(context, model) }
    }
    return state
}
