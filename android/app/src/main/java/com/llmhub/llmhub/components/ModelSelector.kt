package com.llmhub.llmhub.components

import androidx.compose.animation.*
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.hasNativeVoiceSupport
import com.llmhub.llmhub.data.isLfm3Omni
import com.llmhub.llmhub.data.isLfm3Speech
import com.llmhub.llmhub.data.isInkling2
import com.llmhub.llmhub.inference.WhisperBackend
import com.llmhub.llmhub.inference.LlmBackend

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelSelectorCard(
    models: List<LLMModel>,
    selectedModel: LLMModel?,
    onModelSelected: (LLMModel) -> Unit,
    selectedBackend: LlmBackend?,
    selectedNpuDeviceId: String? = null,
    onBackendSelected: ((LlmBackend, String?) -> Unit)?,
    onLoadModel: () -> Unit,
    isLoading: Boolean,
    isModelLoaded: Boolean = false,
    onUnloadModel: (() -> Unit)? = null,
    filterMultimodalOnly: Boolean = false,
    modifier: Modifier = Modifier,
    extraContent: (@Composable ColumnScope.() -> Unit)? = null,
    /** Settings drawn right under the backend choice, in the same group (Live Camera's Audio Backend). */
    backendExtraContent: (@Composable ColumnScope.() -> Unit)? = null,
    voiceModels: List<LLMModel> = emptyList(),
    selectedVoiceModel: LLMModel? = null,
    onVoiceModelSelected: ((LLMModel?) -> Unit)? = null,
    selectedAsrBackend: WhisperBackend? = null,
    onAsrBackendSelected: ((WhisperBackend) -> Unit)? = null,
    llmModelLabel: String? = null,
    voiceModelLabel: String? = null,
    backendLabel: String? = null,
    /** The screen's flash streaming state when it shows the switch, so the NPU option follows it. */
    flashStreamingState: FlashStreamingState? = null,
    /** The feature's own settings store (a [com.llmhub.llmhub.data.ConfigScope] value; null for AI Chat). */
    configScope: String? = null
) {
    val filteredModels = if (filterMultimodalOnly) {
        models.filter { it.supportsAudio || it.supportsVision }
    } else {
        models
    }
    
    var showModelMenu by remember { mutableStateOf(false) }
    var showBackendMenu by remember { mutableStateOf(false) }
    val isNpuSelected = selectedBackend == LlmBackend.GPU &&
        (selectedNpuDeviceId?.startsWith("dev", ignoreCase = true) == true)
    val flashStreaming = flashStreamingState ?: rememberFlashStreamingState(selectedModel, configScope)
    // Flash streaming reads the prompt on the NPU only when it can multiply by every expert type. Without that the
    // NPU is left out, and a saved NPU choice moves to the CPU, where the engine streams these experts anyway.
    // Inkling 2 has no NPU path at all (see LlamaCppInferenceService).
    val npuHidden = flashStreaming.npuHidden || selectedModel?.isInkling2() == true
    LaunchedEffect(npuHidden, isNpuSelected) {
        if (npuHidden && isNpuSelected) onBackendSelected?.invoke(LlmBackend.CPU, null)
    }
    
    Card(
        shape = RoundedCornerShape(24.dp),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surfaceVariant
        ),
        modifier = modifier
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // Title
            Text(
                text = stringResource(R.string.select_model_title),
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
                color = MaterialTheme.colorScheme.primary
            )
            
            if (filteredModels.isEmpty()) {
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
                            text = stringResource(
                                if (filterMultimodalOnly) R.string.multimodal_models_only 
                                else R.string.download_models_first
                            ),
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
                        value = selectedModel?.name ?: (llmModelLabel ?: stringResource(R.string.select_model)),
                        onValueChange = {},
                        readOnly = true,
                        label = { Text(llmModelLabel ?: stringResource(R.string.select_model)) },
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
                        filteredModels.forEach { model ->
                            DropdownMenuItem(
                                text = { 
                                    Text(
                                        text = model.name,
                                        style = MaterialTheme.typography.bodyMedium,
                                        fontWeight = FontWeight.Medium
                                    )
                                },
                                onClick = {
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
                                }
                            )
                        }
                    }
                }

                // Voice Model Dropdown
                if (onVoiceModelSelected != null) {
                    var showVoiceModelMenu by remember { mutableStateOf(false) }
                    val showGemmaOption = selectedModel?.hasOwnVoiceOption() == true
                    val ownVoiceName = selectedModel?.ownVoiceOptionName() ?: stringResource(R.string.gemma_voice_option)
                    val currentVoiceText = if (selectedVoiceModel == null) {
                        if (showGemmaOption) ownVoiceName
                        else stringResource(R.string.select_model)
                    } else {
                        selectedVoiceModel.name
                    }
                    
                    ExposedDropdownMenuBox(
                        expanded = showVoiceModelMenu,
                        onExpandedChange = { showVoiceModelMenu = !showVoiceModelMenu }
                    ) {
                        OutlinedTextField(
                            value = currentVoiceText,
                            onValueChange = {},
                            readOnly = true,
                            label = { Text(voiceModelLabel ?: stringResource(R.string.voice_model)) },
                            trailingIcon = { 
                                ExposedDropdownMenuDefaults.TrailingIcon(expanded = showVoiceModelMenu) 
                            },
                            leadingIcon = {
                                Icon(Icons.Default.Mic, contentDescription = null)
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .menuAnchor(),
                            colors = ExposedDropdownMenuDefaults.outlinedTextFieldColors(),
                            shape = RoundedCornerShape(16.dp)
                        )
                        ExposedDropdownMenu(
                            expanded = showVoiceModelMenu,
                            onDismissRequest = { showVoiceModelMenu = false }
                        ) {
                            if (showGemmaOption) {
                                DropdownMenuItem(
                                    text = { 
                                        Text(
                                            text = ownVoiceName,
                                            style = MaterialTheme.typography.bodyMedium,
                                            fontWeight = FontWeight.Medium
                                        )
                                    },
                                    onClick = {
                                        onVoiceModelSelected(null)
                                        showVoiceModelMenu = false
                                    },
                                    leadingIcon = {
                                        if (selectedVoiceModel == null) {
                                            Icon(
                                                Icons.Default.CheckCircle,
                                                contentDescription = null,
                                                tint = MaterialTheme.colorScheme.primary
                                            )
                                        }
                                    }
                                )
                            }
                            voiceModels.forEach { model ->
                                DropdownMenuItem(
                                    text = { 
                                        Text(
                                            text = model.name,
                                            style = MaterialTheme.typography.bodyMedium,
                                            fontWeight = FontWeight.Medium
                                        )
                                    },
                                    onClick = {
                                        onVoiceModelSelected(model)
                                        showVoiceModelMenu = false
                                    },
                                    leadingIcon = {
                                        if (selectedVoiceModel?.name == model.name) {
                                            Icon(
                                                Icons.Default.CheckCircle,
                                                contentDescription = null,
                                                tint = MaterialTheme.colorScheme.primary
                                            )
                                        }
                                    }
                                )
                            }
                        }
                    }
                }
                
                // ASR backend selection. LiteRT-LM recognizers run on GPU or CPU (CPU only when the model has no working
                // GPU path, so there is nothing to pick); Whisper (whisper.cpp) runs on the CPU, on the GPU (Vulkan) where
                // GGUF LLMs may use Vulkan, or, on Snapdragon chips with llama.cpp HTP kernels, the Hexagon NPU; ML Kit
                // picks its own hardware.
                // Granite Speech (LiteRT-LM engine) and Parakeet Ultra's GPU download offer the same CPU/GPU choice as the
                // AudioTranscriber recognizers.
                val isParakeetVoice = (com.llmhub.llmhub.data.AsrModels.isParakeet(selectedVoiceModel) ||
                    com.llmhub.llmhub.data.AsrModels.isGraniteSpeech(selectedVoiceModel) ||
                    com.llmhub.llmhub.data.AsrModels.isParakeetUltra(selectedVoiceModel)) && selectedVoiceModel?.supportsGpu == true
                val isWhisperVoice = com.llmhub.llmhub.data.AsrModels.isWhisperCpp(selectedVoiceModel)
                val isWhisperNpuVoice = isWhisperVoice && com.llmhub.llmhub.data.AsrModels.whisperNpuAvailable()
                val isWhisperGpuVoice = isWhisperVoice && com.llmhub.llmhub.data.AsrModels.whisperGpuAvailable()
                if (onAsrBackendSelected != null && (isParakeetVoice || isWhisperNpuVoice || isWhisperGpuVoice) && selectedAsrBackend != null) {
                    var showAsrBackendMenu by remember { mutableStateOf(false) }
                    val shownAsrBackend = when {
                        isParakeetVoice && selectedAsrBackend == WhisperBackend.NPU -> WhisperBackend.GPU
                        isWhisperVoice && selectedAsrBackend == WhisperBackend.GPU && !isWhisperGpuVoice -> WhisperBackend.CPU
                        isWhisperVoice && selectedAsrBackend == WhisperBackend.NPU && !isWhisperNpuVoice -> WhisperBackend.CPU
                        else -> selectedAsrBackend
                    }
                    ExposedDropdownMenuBox(
                        expanded = showAsrBackendMenu,
                        onExpandedChange = { showAsrBackendMenu = !showAsrBackendMenu }
                    ) {
                        OutlinedTextField(
                            value = when (shownAsrBackend) {
                                WhisperBackend.CPU -> stringResource(R.string.backend_cpu)
                                WhisperBackend.GPU -> stringResource(R.string.backend_gpu)
                                WhisperBackend.NPU -> stringResource(R.string.backend_npu)
                            },
                            onValueChange = {},
                            readOnly = true,
                            label = { Text(stringResource(R.string.asr_model_backend)) },
                            trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = showAsrBackendMenu) },
                            leadingIcon = {
                                Icon(
                                    when (shownAsrBackend) {
                                        WhisperBackend.NPU -> Icons.Default.Bolt
                                        WhisperBackend.GPU -> Icons.Default.Speed
                                        else -> Icons.Default.Computer
                                    },
                                    contentDescription = null
                                )
                            },
                            modifier = Modifier.fillMaxWidth().menuAnchor(),
                            colors = ExposedDropdownMenuDefaults.outlinedTextFieldColors(),
                            shape = RoundedCornerShape(16.dp)
                        )
                        ExposedDropdownMenu(
                            expanded = showAsrBackendMenu,
                            onDismissRequest = { showAsrBackendMenu = false }
                        ) {
                            DropdownMenuItem(
                                text = { Text(stringResource(R.string.backend_cpu)) },
                                onClick = { onAsrBackendSelected(WhisperBackend.CPU); showAsrBackendMenu = false },
                                leadingIcon = { Icon(Icons.Default.Computer, contentDescription = null) },
                                trailingIcon = { if (shownAsrBackend == WhisperBackend.CPU) Icon(Icons.Default.CheckCircle, null, tint = MaterialTheme.colorScheme.primary) }
                            )
                            if (isParakeetVoice || isWhisperGpuVoice) {
                                DropdownMenuItem(
                                    text = { Text(stringResource(R.string.backend_gpu)) },
                                    onClick = { onAsrBackendSelected(WhisperBackend.GPU); showAsrBackendMenu = false },
                                    leadingIcon = { Icon(Icons.Default.Speed, contentDescription = null) },
                                    trailingIcon = { if (shownAsrBackend == WhisperBackend.GPU) Icon(Icons.Default.CheckCircle, null, tint = MaterialTheme.colorScheme.primary) }
                                )
                            }
                            if (isWhisperNpuVoice) {
                                DropdownMenuItem(
                                    text = { Text(stringResource(R.string.backend_npu)) },
                                    onClick = { onAsrBackendSelected(WhisperBackend.NPU); showAsrBackendMenu = false },
                                    leadingIcon = { Icon(Icons.Default.Bolt, contentDescription = null) },
                                    trailingIcon = { if (shownAsrBackend == WhisperBackend.NPU) Icon(Icons.Default.CheckCircle, null, tint = MaterialTheme.colorScheme.primary) }
                                )
                            }
                        }
                    }
                }

                // Backend Selection
                val isLiteRtLmGemma4_12B = remember(selectedModel) {
                    selectedModel?.modelFormat == "litertlm" &&
                        (selectedModel.name.contains("Gemma-4 12B", ignoreCase = true) ||
                            selectedModel.name.contains("Gemma 4 12B", ignoreCase = true))
                }
                // Chat models compiled for this chip's NPU (Gemma 4 E2B, Gemma-3 1B) run only there: nothing to pick.
                val isNpuOnlyModel = remember(selectedModel) { com.llmhub.llmhub.data.ModelData.isLiteRtLmNpuChatModel(selectedModel) }
                // Gemini Nano runs where AICore puts it (the NPU on Snapdragon): the app has no backend to pick.
                val isGeminiNano = remember(selectedModel) { com.llmhub.llmhub.data.GeminiNano.isGeminiNano(selectedModel) }
                AnimatedVisibility(
                    visible = onBackendSelected != null && selectedModel != null && selectedBackend != null && !isLiteRtLmGemma4_12B &&
                        !isNpuOnlyModel && !isGeminiNano,
                    enter = fadeIn() + expandVertically()
                ) {
                    ExposedDropdownMenuBox(
                        expanded = showBackendMenu,
                        onExpandedChange = { showBackendMenu = !showBackendMenu }
                    ) {
                        OutlinedTextField(
                            value = when(selectedBackend) {
                                LlmBackend.GPU -> if (isNpuSelected) stringResource(R.string.backend_npu) else stringResource(R.string.backend_gpu)
                                LlmBackend.CPU -> stringResource(R.string.backend_cpu)
                                else -> backendLabel ?: stringResource(R.string.select_backend)
                            },
                            onValueChange = {},
                            readOnly = true,
                            label = { Text(backendLabel ?: stringResource(R.string.select_backend)) },
                            trailingIcon = { 
                                ExposedDropdownMenuDefaults.TrailingIcon(expanded = showBackendMenu) 
                            },
                            leadingIcon = {
                                Icon(
                                    when {
                                        isNpuSelected -> Icons.Default.Bolt
                                        selectedBackend == LlmBackend.GPU -> Icons.Default.Speed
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
                            // CPU Option
                            DropdownMenuItem(
                                text = { Text(stringResource(R.string.backend_cpu)) },
                                onClick = {
                                    onBackendSelected?.invoke(LlmBackend.CPU, null)
                                    showBackendMenu = false
                                },
                                leadingIcon = {
                                    Icon(Icons.Default.Computer, contentDescription = null)
                                },
                                trailingIcon = {
                                    if (selectedBackend == LlmBackend.CPU) {
                                        Icon(
                                            Icons.Default.CheckCircle,
                                            contentDescription = null,
                                            tint = MaterialTheme.colorScheme.primary
                                        )
                                    }
                                }
                            )
                            
                            // GPU Option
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
                                        // GPU selection clears any previously selected NPU device
                                        onBackendSelected?.invoke(LlmBackend.GPU, null)
                                        showBackendMenu = false
                                    }
                                },
                                enabled = gpuSupported,
                                leadingIcon = {
                                    Icon(Icons.Default.Speed, contentDescription = null)
                                },
                                trailingIcon = {
                                    if (selectedBackend == LlmBackend.GPU && gpuSupported && !isNpuSelected) {
                                        Icon(
                                            Icons.Default.CheckCircle,
                                            contentDescription = null,
                                            tint = MaterialTheme.colorScheme.primary
                                        )
                                    }
                                }
                            )

                            // NPU Option (GGUF-on-Hexagon). Show only for GGUF models on Qualcomm devices.
                            val showNpuOption = selectedModel?.modelFormat == "gguf" && com.llmhub.llmhub.data.DeviceInfo.isLlamaCppHexagonSupported() &&
                                !npuHidden
                            if (showNpuOption) {
                                DropdownMenuItem(
                                    text = { NpuOptionText(showLargeModelHint = true) },
                                    onClick = {
                                        // Represent NPU by selecting GPU backend + deviceId="dev0"
                                        onBackendSelected?.invoke(LlmBackend.GPU, "dev0")
                                        showBackendMenu = false
                                    },
                                    leadingIcon = { Icon(Icons.Default.Bolt, contentDescription = null) },
                                    trailingIcon = {
                                        if (isNpuSelected) {
                                            Icon(
                                                Icons.Default.CheckCircle,
                                                contentDescription = null,
                                                tint = MaterialTheme.colorScheme.primary
                                            )
                                        }
                                    }
                                )
                            }
                        }
                    }
                }
                backendExtraContent?.let { content ->
                    if (selectedModel != null) content()
                }
                
                // Load/Reload/Unload Model Buttons
                val showGemmaOption = selectedModel?.hasOwnVoiceOption() == true
                val isConfigValid = if (onVoiceModelSelected != null) {
                    selectedModel != null && (showGemmaOption || selectedVoiceModel != null)
                } else {
                    selectedModel != null
                }

                AnimatedVisibility(
                    // Speech recognition models load without an LLM backend; some have no backend choice at all.
                    visible = selectedModel != null && (selectedBackend != null || selectedVoiceModel?.category == "asr"),
                    enter = fadeIn() + expandVertically()
                ) {
                    Column(
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        // Load or Reload Model Button
                        Button(
                            onClick = onLoadModel,
                            modifier = Modifier.fillMaxWidth(),
                            enabled = !isLoading && isConfigValid,
                            shape = RoundedCornerShape(16.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = MaterialTheme.colorScheme.primary
                            )
                        ) {
                            if (isLoading) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(20.dp),
                                    color = MaterialTheme.colorScheme.onPrimary
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(stringResource(R.string.model_loading), fontWeight = FontWeight.Bold)
                            } else {
                                Text(
                                    text = stringResource(
                                        if (isModelLoaded) R.string.reload_model 
                                        else R.string.load_model
                                    ), 
                                    fontWeight = FontWeight.Bold
                                )
                            }
                        }
                        
                        // Unload Model Button (only show when model is loaded)
                        if (isModelLoaded && onUnloadModel != null) {
                            OutlinedButton(
                                onClick = onUnloadModel,
                                modifier = Modifier.fillMaxWidth(),
                                shape = RoundedCornerShape(16.dp),
                                colors = ButtonDefaults.outlinedButtonColors(
                                    contentColor = MaterialTheme.colorScheme.error
                                ),
                                border = BorderStroke(1.dp, MaterialTheme.colorScheme.error)
                            ) {
                                Icon(
                                    Icons.Default.PowerOff,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp)
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(stringResource(R.string.unload_model), fontWeight = FontWeight.Bold)
                            }
                        }
                    }
                }
            }

            extraContent?.let { content ->
                Spacer(modifier = Modifier.height(8.dp))
                content()
            }
        }
    }
}

/** The Voice dropdown's first option, the model's own hearing: Gemma's audio, or LFM3 Audio / Omni's speech. */
private fun LLMModel.hasOwnVoiceOption(): Boolean = hasNativeVoiceSupport() || isLfm3Speech()

/** That option's name: the model family's name (a brand, not translated); null for Gemma's translated label. */
private fun LLMModel.ownVoiceOptionName(): String? = when {
    isLfm3Omni() -> "LFM3 Omni"
    isLfm3Speech() -> "LFM3 Audio"
    else -> null
}
