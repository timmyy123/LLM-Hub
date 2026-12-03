package com.llmhub.llmhub.inference

/**
 * The compute backend an LLM is loaded on, as picked in the model settings sheets. Saved configs store [name]
 * ("CPU"/"GPU"), the same strings the MediaPipe enum used, so existing settings keep working. NPU builds pick
 * their NPU through the device id, not through this enum.
 */
enum class LlmBackend { CPU, GPU }
